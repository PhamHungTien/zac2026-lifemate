"""SFT trên GPU (PyTorch): LoRA hoặc full fine-tune; loss trên mọi token assistant được đánh dấu."""
import json, argparse, math, random, time, os, hashlib
from pathlib import Path
from sft_utils import encode_segments, accumulation_group_size
from checkpoint_store import publish_checkpoint
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lora", type=int, default=64, help="rank; 0 = full fine-tune"); ap.add_argument("--alpha", type=float, default=128)
ap.add_argument("--bs_tokens", type=int, default=32768, help="số token mỗi micro-batch (đóng gói theo độ dài)")
ap.add_argument("--accum", type=int, default=1); ap.add_argument("--max_len", type=int, default=12000)
ap.add_argument("--no_ckpt", action="store_true"); ap.add_argument("--pad_to", type=int, default=0, help="đệm độ dài lên bội số này (giảm compile lại kernel fla)"); ap.add_argument("--single", action="store_true", help="mỗi micro-batch 1 chuỗi, không mask (flash sdpa)"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--warmup", type=float, default=0.05)
ap.add_argument("--save_every", type=int, default=0, help="lưu checkpoint đầy đủ (adapter + optimizer + scheduler + bước + RNG) mỗi N bước tối ưu vào OUT/resume/")
ap.add_argument("--resume", action="store_true", help="tiếp tục từ OUT/resume/ nếu có")
ap.add_argument("--device", default="cuda", help="cuda (pod) hoặc mps (GPU Mac)"); ap.add_argument("--init_adapter", help="train tiếp từ adapter LoRA có sẵn (PEFT)")
ap.add_argument("--dry_run", action="store_true", help="CPU tokenizer/data preflight only; no model weights or training")
ap.add_argument("--keep_order", action="store_true", help="không shuffle: giữ thứ tự file (E66 arm C xen kẽ hành động/phụ)")
ap.add_argument("--lr_b_ratio", type=float, default=1.0, help="LoRA+ (14/11): lr của lora_B = lr_b_ratio × lr (lora_A dùng lr)"); ap.add_argument("--snap_from", type=float, default=0.0); ap.add_argument("--snap_every", type=int, default=0, help="lưu bản adapter snap_<bước> mỗi N bước từ snap_from·tổng bước (để trung bình đuôi)")
a = ap.parse_args()
if a.accum < 1 or a.epochs <= 0 or not 2 <= a.max_len <= 16384 or a.lr <= 0 or a.bs_tokens < 1 or a.pad_to < 0:
    ap.error("invalid accumulation/epochs/context/lr/batch/padding configuration")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

tok = AutoTokenizer.from_pretrained(a.model)

def encode(ex):
    return encode_segments(ex, tok, a.max_len)

data = []; W = []
with open(a.data, encoding="utf-8") as f:
    for line_number, line in enumerate(f, 1):
        if not line.strip():
            continue
        try:
            ex = json.loads(line); data.append(encode(ex)); W.append(float(ex.get("loss_w", 1.0)))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{a.data}:{line_number}: {exc}") from exc
if not data:
    raise ValueError("empty SFT dataset")
if any(w != 1.0 for w in W) and not a.single:
    raise ValueError("loss_w requires --single (per-sequence loss)")
if any(not (0 < w <= 10) for w in W):
    raise ValueError("loss_w out of range")
print(f"{len(data)} ex, mean len {sum(len(i) for i,_ in data)/len(data):.0f}, max {max(len(i) for i,_ in data)}", flush=True)
data_digest = hashlib.sha256()
with open(a.data, "rb") as f:
    for block in iter(lambda: f.read(1024 * 1024), b""):
        data_digest.update(block)
data_sha256 = data_digest.hexdigest()
print("data_sha256", data_sha256, flush=True)
if a.dry_run:
    print("SFT_PREFLIGHT_OK; no weights loaded", flush=True)
    raise SystemExit(0)

model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(a.device)
if not a.no_ckpt: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
if a.lora:
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=a.lora, lora_alpha=a.alpha, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else: model = get_peft_model(model, cfg)
    if not a.no_ckpt: model.enable_input_require_grads()
    model.print_trainable_parameters()


def batches(epoch_seed):
    idx = list(range(len(data)))
    if not a.keep_order: random.Random(epoch_seed).shuffle(idx)
    if a.single: return [[i] for i in idx]
    # gom theo độ dài trong cửa sổ 64 để ít padding
    out = []
    for w in range(0, len(idx), 64):
        chunk = sorted(idx[w:w + 64], key=lambda i: len(data[i][0]))
        cur = []
        for i in chunk:
            L = max([len(data[j][0]) for j in cur + [i]])
            if cur and L * (len(cur) + 1) > a.bs_tokens:
                out.append(cur); cur = []
            cur.append(i)
        if cur: out.append(cur)
    random.Random(epoch_seed + 1).shuffle(out)
    return out

nep = math.ceil(a.epochs)
all_b = []
for e in range(nep): all_b += batches(a.seed * 1000 + e)
all_b = all_b[: int(len(all_b) * a.epochs / nep)]
if not all_b:
    raise ValueError("configuration produces zero training batches")
steps = math.ceil(len(all_b) / a.accum)
params = [p for p in model.parameters() if p.requires_grad]
if a.lr_b_ratio != 1.0 and a.lora:   # LoRA+ (Hayou+ 2024): lr riêng cho ma trận B
    _gB = [p for n_, p in model.named_parameters() if p.requires_grad and "lora_B" in n_]; _gA = [p for n_, p in model.named_parameters() if p.requires_grad and "lora_B" not in n_]
    opt = torch.optim.AdamW([{"params": _gA, "lr": a.lr}, {"params": _gB, "lr": a.lr * a.lr_b_ratio}], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=(a.device == "cuda"))
    print(f"LoRA+: {len(_gA)} tensor A lr {a.lr}, {len(_gB)} tensor B lr {a.lr * a.lr_b_ratio}", flush=True)
else:
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), fused=(a.device == "cuda"))
sch = get_cosine_schedule_with_warmup(opt, int(a.warmup * steps), steps)
RES = Path(a.out) / "resume"; start_bi = 0
def save_resume(bi_done, s):
    def write(tmp):
        model.save_pretrained(tmp)
        torch.save({"opt": opt.state_dict(), "sch": sch.state_dict(), "bi_done": bi_done, "step": s, "py_rng": random.getstate(), "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if a.device == "cuda" else None, "args": vars(a), "data_sha256": data_sha256}, tmp / "state.pt")
    publish_checkpoint(RES, write)
    print(f"đã lưu checkpoint tiếp tục tại bước {s} ({RES}); bản trước được giữ", flush=True)
if a.resume and not (RES / "state.pt").exists():
    raise ValueError("resume requested but no resumable state.pt exists")
if a.resume:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(str(RES / "adapter_model.safetensors")))
    st = torch.load(RES / "state.pt", weights_only=False)
    if st.get("data_sha256") != data_sha256:
        raise ValueError("resume dataset identity missing or changed; use a fresh output or explicitly migrate the old checkpoint")
    if st["bi_done"] % a.accum:
        raise ValueError("resume must start at an optimizer boundary")
    for key in ("model", "accum", "max_len", "single", "pad_to", "epochs", "seed", "lr", "warmup", "lora", "alpha", "bs_tokens", "init_adapter"):
        if st["args"].get(key) != vars(a).get(key):
            raise ValueError(f"resume configuration changed: {key}")
    opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
    random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]) if "np_rng" in st else None; torch.set_rng_state(st["torch_rng"]); (torch.cuda.set_rng_state_all(st["cuda_rng"]) if a.device == "cuda" else None); start_bi = st["bi_done"]
    print(f"tiếp tục từ bước {st['step']} (lô {start_bi})", flush=True)
model.train(); t0 = time.time(); ntok = 0
for bi, b in enumerate(all_b):
    if bi < start_bi: continue
    L = max(len(data[i][0]) for i in b)
    if a.pad_to: L = ((L + a.pad_to - 1) // a.pad_to) * a.pad_to
    if L > 16384:
        raise ValueError("padding would exceed competition context limit")
    x = torch.full((len(b), L), tok.pad_token_id or 0); y = torch.full((len(b), L), -100); m = torch.zeros((len(b), L), dtype=torch.long)
    for r, i in enumerate(b):
        ids, lab = data[i]; x[r, :len(ids)] = torch.tensor(ids); y[r, :len(lab)] = torch.tensor(lab); m[r, :len(ids)] = 1
    x, y, m = x.to(a.device), y.to(a.device), m.to(a.device)
    inner = model.get_base_model() if a.lora else model
    hs = inner.model(input_ids=x, attention_mask=None if a.single else m).last_hidden_state[:, :-1]
    tgt = y[:, 1:]; sel = tgt != -100
    logits = inner.lm_head(hs[sel]).float()
    loss = torch.nn.functional.cross_entropy(logits, tgt[sel])
    if a.single and W[b[0]] != 1.0: loss = loss * W[b[0]]
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite SFT loss at batch {bi}")
    group_size = accumulation_group_size(bi, len(all_b), a.accum)
    (loss / group_size).backward(); ntok += int(m.sum())
    del hs, logits
    if a.device == "mps": torch.mps.empty_cache()   # Mac: trả cache MPS sau mỗi micro-step, tránh swap nặng (31/10)
    if (bi + 1) % a.accum == 0 or bi == len(all_b) - 1:
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        s = math.ceil((bi + 1) / a.accum)
        if s % 10 == 0 or s == 1:
            el = time.time() - t0; ds = max(1, s - start_bi // a.accum)
            print(f"step {s}/{steps} loss {loss.item():.4f} lr {sch.get_last_lr()[0]:.2e} {ntok/el:.0f} tok/s eta {el/ds*(steps-s)/60:.1f}m", flush=True)
        if a.save_every and s % a.save_every == 0 and s < steps: save_resume(bi + 1, s)
        if a.snap_every and a.lora and s >= a.snap_from * steps and s % a.snap_every == 0 and s < steps: model.save_pretrained(str(Path(a.out) / f"snap_{s}")); print(f"snap {s}", flush=True)
Path(a.out).mkdir(parents=True, exist_ok=True)
if a.lora: model.save_pretrained(a.out)
else: model.save_pretrained(a.out, safe_serialization=True)
tok.save_pretrained(a.out)
print("saved", a.out, f"{(time.time()-t0)/60:.1f} min")
