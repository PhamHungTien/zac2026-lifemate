"""Fine-tune Gipformer 1.5 (icefall Zipformer transducer, g-group-ai-lab/gipformer1.5-68M-rnnt, MIT) trên audio cuộc thi.
CHỈ dùng các mẫu trong --train_ids (mọi lượt user có audio: lịch sử + yêu cầu cuối, nhãn = audio_text của BTC).
Nhãn chuẩn hoá theo kiểu dữ liệu gốc của Gipformer: CHỮ HOA, bỏ dấu câu, chữ số -> chữ đọc. Đánh giá WER (vi_norm) mỗi epoch trên --dev_ids,
lưu trạng thái tốt nhất thành <out>/epoch-99.pt ({"model": state_dict}) để export-onnx.py của icefall dùng.
python gip_ft.py --icefall ICEFALL --model_dir HF_DIR --train_ids ../splits_train.txt --dev_ids ../splits_dev.txt --out ../ckpt/gip_ft_tr --epochs 12"""
import argparse, os, sys, json, math, random, re, time, types, importlib.abc, importlib.util, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_split, ROOT
from vi_norm import norm as wer_norm, read_int

class _Mock(types.ModuleType):
    class _D:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return self
        def __getattr__(self, n): return type(self)()
    def __getattr__(self, n): return self._D
class _LhotseFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):   # như infer_pytorch.py của gipformer (lhotse chỉ cần cho dataloader gốc)
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lhotse" or fullname.startswith("lhotse."): return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None
    def create_module(self, spec):
        m = _Mock(spec.name); m.__path__ = []; m.__file__ = "<mocked>"; m.__version__ = "0.0.0"; return m
    def exec_module(self, module): pass

# ---- nhãn: số -> chữ đọc tự nhiên (mươi lăm / mươi mốt), giữ chữ, bỏ dấu câu, CHỮ HOA
def _natural(words):
    s = " ".join(words)
    s = re.sub(r"\bmươi năm\b", "mươi lăm", s); s = re.sub(r"\bmười năm\b", "mười lăm", s); s = re.sub(r"\b(hai|ba|bốn|năm|sáu|bảy|tám|chín) mươi một\b", r"\1 mươi mốt", s)
    return s
def to_target(t):
    s = unicodedata.normalize("NFC", str(t)).lower()
    s = re.sub(r"(\d)[.,](?=\d{3}\b)", r"\1", s)
    s = re.sub(r"(\d+)\s*:\s*(\d+)", lambda m: f"{m.group(1)} giờ {int(m.group(2))}", s)
    s = re.sub(r"(\d+)\s*h\b", r"\1 giờ", s); s = re.sub(r"(\d+)\s*k\b", r"\1 nghìn", s); s = re.sub(r"(\d+)\s*đ\b", r"\1 đồng", s)
    s = s.replace("%", " phần trăm ")
    s = re.sub(r"(\d+),(\d+)", r"\1 phẩy \2", s)
    s = re.sub(r"[^\w\s]", " ", s)
    out = []
    for w in s.split():
        if w.isdigit() and len(w) <= 12: out.append(_natural(read_int(int(w))))
        elif re.search(r"\d", w): return None                    # còn chữ số lẫn chữ (vd 4g, b12) -> bỏ câu, tránh nhãn sai
        else: out.append(w)
    return " ".join(out).upper() if out else None

def utts(ids, tr):
    out = []
    for i in ids:
        it = tr[i]
        for h in it["history"]:
            if h["role"] == "user" and h.get("audio"): out.append((h["audio"], h.get("audio_text", "")))
        out.append((it["audio"], it["audio_text"]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icefall", required=True); ap.add_argument("--model_dir", required=True)
    ap.add_argument("--train_ids", required=True); ap.add_argument("--dev_ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--lr", type=float, default=0.002); ap.add_argument("--max_dur", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--specaug", type=int, default=1); ap.add_argument("--eval_only", type=int, default=0)
    ap.add_argument("--select", default="best", help="best = epoch có WER dev thấp nhất; hoặc số epoch cố định (dùng cho bản train toàn bộ, không có dev sạch)")
    a, rest = ap.parse_known_args()
    ice = Path(a.icefall)
    sys.meta_path.insert(0, _LhotseFinder())
    for p in [ice, ice / "egs/librispeech/ASR", ice / "egs/librispeech/ASR/zipformer"]: sys.path.insert(0, str(p))
    import torch, k2, kaldifeat, sentencepiece as spm, soundfile as sf
    from torch.nn.utils.rnn import pad_sequence
    from train import get_parser, get_model, get_params
    from beam_search import greedy_search_batch
    from optim import ScaledAdam, Eden
    from icefall.utils import get_parameter_groups_with_lrs
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mp = get_parser(); margs = mp.parse_args(rest)   # đủ mặc định train.py (context_size=2 như export-onnx.py, prune_range, lm/am_scale...)
    params = get_params(); params.update(vars(margs))
    for k, v in dict(prune_range=5, lm_scale=0.25, am_scale=0.0, simple_loss_scale=0.5).items():   # mặc định get_parser() của train.py (không nằm trong add_model_arguments)
        if k not in params: params[k] = v
    md = Path(a.model_dir); toks = k2.SymbolTable.from_file(str(md / "tokens.txt"))
    params.blank_id = toks["<blk>"]; params.unk_id = toks["<unk>"]
    n = sum(1 for s in toks.symbols if not s.startswith("#")); n -= 1 if toks["<blk>"] == 0 else 0; params.vocab_size = n + 1
    model = get_model(params)
    ck = torch.load(md / "model.pt", map_location="cpu", weights_only=False); sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[gip_ft] tham số {sum(p.numel() for p in model.parameters()):,}; thiếu khoá {len(miss)} {miss[:5]}; thừa khoá {len(unexp)} {unexp[:5]}", flush=True)
    assert not [k for k in miss if not k.startswith(("ctc_output", "attention_decoder"))], "kiến trúc icefall không khớp model.pt"
    model.to(dev)
    sp = spm.SentencePieceProcessor(); sp.load(str(md / "bpe.model"))
    tr = {x["id"]: x for x in load_split("train")}
    def load(ids_file, train):
        rows = []; skip = 0
        for au, t in utts(open(ids_file).read().split(), tr):
            tg = to_target(t)
            if train and not tg: skip += 1; continue
            w, sr = sf.read(str(ROOT / "train" / au), dtype="float32")
            if w.ndim > 1: w = w.mean(1)
            assert sr == 16000, sr
            rows.append(dict(audio=au, ref=t, tgt=tg, wav=w, dur=len(w) / 16000))
        return rows, skip
    TR, sk = load(a.train_ids, True); DV, _ = load(a.dev_ids, False)
    print(f"[gip_ft] train {len(TR)} câu ({sum(r['dur'] for r in TR)/3600:.2f} h, bỏ {sk} câu nhãn có chữ số lạ), dev {len(DV)} câu", flush=True)
    opts = kaldifeat.FbankOptions(); opts.device = dev; opts.frame_opts.dither = 0; opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000; opts.mel_opts.num_bins = 80; opts.mel_opts.high_freq = -400; fbank = kaldifeat.Fbank(opts)
    def feats(rows, aug=False):
        fs = fbank([torch.from_numpy(r["wav"]).to(dev) for r in rows])
        if aug:
            g = []
            for f in fs:
                f = f.clone(); T = f.shape[0]
                for _ in range(2):
                    w = random.randint(0, 27); s0 = random.randint(0, 80 - w); f[:, s0:s0 + w] = f.mean()
                nm = max(1, int(T / 200)); mw = max(1, int(min(100, 0.15 * T / nm)))
                for _ in range(nm):
                    w = random.randint(0, mw); s0 = random.randint(0, max(0, T - w)); f[s0:s0 + w, :] = f.mean()
                g.append(f)
            fs = g
        lens = torch.tensor([f.shape[0] for f in fs], device=dev)
        return pad_sequence(fs, batch_first=True, padding_value=math.log(1e-10)), lens
    def batches(rows, shuffle):
        rows = sorted(rows, key=lambda r: r["dur"]); out = []; cur = []; d = 0
        for r in rows:
            if cur and d + r["dur"] > a.max_dur: out.append(cur); cur = []; d = 0
            cur.append(r); d += r["dur"]
        if cur: out.append(cur)
        if shuffle: random.shuffle(out)
        return out
    def ed(x, y):
        p = list(range(len(y) + 1))
        for i in range(1, len(x) + 1):
            c = [i] + [0] * len(y)
            for j in range(1, len(y) + 1): c[j] = min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x[i - 1] != y[j - 1]))
            p = c
        return p[-1]
    def evaluate():
        model.eval(); E = N = 0; Ec = Nc = 0; cur = set(tr[i]["audio"] for i in open(a.dev_ids).read().split()); hyps = {}
        with torch.no_grad():
            for b in batches(DV, False):
                x, xl = feats(b); eo, el = model.forward_encoder(x, xl)
                hs = greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)
                for r, h in zip(b, hs):
                    hy = sp.decode(h).lower(); hyps[r["audio"]] = hy; rw, hw = wer_norm(r["ref"]), wer_norm(hy); e = ed(rw, hw)
                    E += e; N += len(rw)
                    if r["audio"] in cur: Ec += e; Nc += len(rw)
        model.train(); return 100 * E / max(N, 1), 100 * Ec / max(Nc, 1), hyps
    os.makedirs(a.out, exist_ok=True); log = []
    w0, wc0, _ = evaluate(); print(f"[gip_ft] epoch 0 (gốc, greedy): WER dev mọi lượt {w0:.2f} | lượt cuối {wc0:.2f}", flush=True); log.append(dict(epoch=0, wer=w0, wer_cur=wc0))
    if a.eval_only: return
    def set_bc(bc):
        for name, m in model.named_modules():
            if hasattr(m, "batch_count"): m.batch_count = bc
            if hasattr(m, "name"): m.name = name
    opt = ScaledAdam(get_parameter_groups_with_lrs(model, lr=a.lr, include_names=True), lr=a.lr, clipping_scale=2.0)
    sch = Eden(opt, 100000.0, 100.0)          # như finetune.py: lr gần như hằng số khi fine-tune
    best = (w0, 0); best_sd = None; step = 0; model.train(); t0 = time.time()
    for ep in range(1, a.epochs + 1):
        sch.step_epoch(ep - 1); tot = 0.0; fr = 0
        for b in batches(TR, True):
            set_bc(100000.0 + step)
            x, xl = feats(b, aug=bool(a.specaug)); y = k2.RaggedTensor(sp.encode([r["tgt"] for r in b], out_type=int))
            out = model(x=x, x_lens=xl, y=y, prune_range=params.prune_range, am_scale=params.am_scale, lm_scale=params.lm_scale)
            simple, pruned = out[0], out[1]
            loss = params.simple_loss_scale * simple + pruned
            assert torch.isfinite(loss), "loss không hữu hạn"
            opt.zero_grad(); loss.backward(); opt.step(); sch.step_batch(step); step += 1
            tot += loss.item(); fr += int(xl.sum())
        w, wc, _ = evaluate(); log.append(dict(epoch=ep, loss_per_frame=tot / fr, wer=w, wer_cur=wc, sec=round(time.time() - t0)))
        print(f"[gip_ft] epoch {ep}: loss/khung {tot/fr:.4f} | WER dev mọi lượt {w:.2f} | lượt cuối {wc:.2f} | {time.time()-t0:.0f}s", flush=True)
        if (a.select == "best" and w < best[0]) or (a.select != "best" and ep == int(a.select)):
            best = (w, ep); best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_sd is None: print("[gip_ft] KHÔNG epoch nào tốt hơn gốc -> không lưu"); json.dump(log, open(f"{a.out}/log.json", "w"), indent=1); return
    torch.save({"model": best_sd}, f"{a.out}/epoch-99.pt")
    json.dump(dict(log=log, best_epoch=best[1], best_wer=best[0], args=vars(a)), open(f"{a.out}/log.json", "w"), indent=1, ensure_ascii=False)
    print(f"[gip_ft] lưu epoch {best[1]} (WER dev {best[0]:.2f}) -> {a.out}/epoch-99.pt", flush=True)

if __name__ == "__main__":
    main()
