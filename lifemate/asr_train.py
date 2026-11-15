"""Fine-tune Whisper (PhoWhisper / turbo) trên audio train. Đánh giá WER trên audio của các mẫu dev."""
import json, argparse, random, time, math, re, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup
from common import ROOT, load_split

def norm_text(s):
    s = unicodedata.normalize("NFC", s.lower()); s = re.sub(r"[^\w\s]", " ", s); return " ".join(s.split())

def utts(ids):
    out = []
    for it in load_split("train"):
        if it["id"] not in ids: continue
        out.append((it["audio"], it["audio_text"]))
        for h in it["history"]:
            if h["role"] == "user": out.append((h["audio"], h["audio_text"]))
    return out

def wav(rel, aug=False, rnd=None):
    a, sr = sf.read(rel if str(rel).startswith("/") else str(ROOT / "train" / rel), dtype="float32")   # đường dẫn tuyệt đối = audio TTS bổ sung
    if a.ndim > 1: a = a.mean(1)
    if aug and rnd is not None:
        if rnd.random() < 0.5:   # đổi tốc độ 0.9-1.1
            f = rnd.uniform(0.9, 1.1); n = int(len(a) / f)
            a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
        if rnd.random() < 0.3:   # nhiễu trắng nhẹ
            a = a + rnd.uniform(0.001, 0.01) * np.random.default_rng(rnd.randint(0, 1 << 30)).standard_normal(len(a)).astype(np.float32)
        a = a * rnd.uniform(0.6, 1.2)
    return a[:16000 * 30]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vinai/PhoWhisper-large"); ap.add_argument("--train_ids", required=True); ap.add_argument("--dev_ids")
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--dev_n", type=int, default=400); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze_encoder", action="store_true"); ap.add_argument("--aug", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[], help="manifest TTS (jsonl: wav tương đối với thư mục manifest, text); chỉ văn bản TRAIN/tổng hợp")
    ap.add_argument("--extra_max", type=int, default=0, help="lấy tối đa N câu TTS (0 = tất cả)"); ap.add_argument("--real_rep", type=int, default=1, help="lặp audio thật R lần")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); rnd = random.Random(a.seed)
    proc = WhisperProcessor.from_pretrained(a.model)
    tokz = proc.tokenizer; tokz.set_prefix_tokens(language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable(); model.config.use_cache = False
    model.config.forced_decoder_ids = None; model.generation_config.forced_decoder_ids = None
    if a.freeze_encoder:
        for p in model.model.encoder.parameters(): p.requires_grad = False
    tr = utts(set(open(a.train_ids).read().split())) * a.real_rep
    ex = []
    for m in a.extra:
        d = Path(m).resolve().parent
        for l in open(m):
            r = json.loads(l); ex.append((str(d / r["wav"]), r["text"]))
    random.Random(7).shuffle(ex); ex = ex[:a.extra_max] if a.extra_max else ex
    print(f"real utts x{a.real_rep}: {len(tr)}, TTS utts: {len(ex)}", flush=True); tr = tr + ex
    dv = utts(set(open(a.dev_ids).read().split())) if a.dev_ids else []
    random.Random(1).shuffle(dv); dv = dv[:a.dev_n] if a.dev_n else dv
    print(f"train utts {len(tr)}, dev utts {len(dv)}", flush=True)

    @torch.no_grad()
    def transcribe(items, bs=32):
        model.eval(); model.config.use_cache = True; res = []
        for i in range(0, len(items), bs):
            f = proc.feature_extractor([wav(r) for r, _ in items[i:i + bs]], sampling_rate=16000, return_tensors="pt").input_features.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids = model.generate(f, language="vi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
            res += [t.strip() for t in tokz.batch_decode(ids, skip_special_tokens=True)]
        model.train(); model.config.use_cache = False; return res

    def wer(items):
        import jiwer
        if not items: return -1
        h = transcribe(items); return 100 * jiwer.wer([norm_text(t) for _, t in items], [norm_text(x) for x in h])

    if dv: print(f"WER before: {wer(dv):.2f}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, fused=True)
    steps = math.ceil(len(tr) * a.epochs / a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train(); t0 = time.time(); step = 0
    order = []
    while len(order) < steps * a.bs:
        idx = list(range(len(tr))); rnd.shuffle(idx); order += idx
    for s in range(steps):
        b = [tr[i] for i in order[s * a.bs:(s + 1) * a.bs]]
        feats = proc.feature_extractor([wav(r, a.aug, rnd) for r, _ in b], sampling_rate=16000, return_tensors="pt").input_features.cuda()
        lab = tokz([t for _, t in b], padding=True, return_tensors="pt")
        labels = lab.input_ids.masked_fill(lab.attention_mask == 0, -100).cuda()
        dec_in = labels[:, :-1].clone(); dec_in[dec_in == -100] = tokz.pad_token_id
        tgt = labels[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_features=feats, decoder_input_ids=dec_in)
        loss = torch.nn.functional.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if s % 20 == 0: print(f"step {s}/{steps} loss {loss.item():.4f} {(time.time()-t0)/60:.1f}m", flush=True)
        if dv and (s + 1) % max(1, steps // 3) == 0: print(f"  WER @ {s+1}: {wer(dv):.2f}", flush=True)
    model.save_pretrained(a.out); proc.save_pretrained(a.out)
    if dv: print(f"WER final: {wer(dv):.2f}", flush=True)
    print("saved", a.out)
