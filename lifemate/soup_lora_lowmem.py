"""Model soup tiết kiệm bộ nhớ (cho Mac): W = W0 + sum_i w_i * dW_i, dW_i = (lora_alpha/r) * B_i @ A_i, cộng TỪNG tensor (float32 tạm) vào
model gốc bf16. Cùng công thức với soup_lora.py (bản đó gộp từng LoRA vào bf16 rồi lấy hiệu -> chỉ khác sai số làm tròn bf16).
python soup_lora_lowmem.py --base Qwen/Qwen3.5-4B --loras A B ... --out DIR"""
import argparse, json, re, hashlib, os, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--loras", nargs="+", required=True)
ap.add_argument("--weights", nargs="*", type=float); ap.add_argument("--out", required=True)
a = ap.parse_args(); w = a.weights or [1.0 / len(a.loras)] * len(a.loras)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
params = dict(model.named_parameters())
def target(mod):  # "model.layers.0.linear_attn.in_proj_a" -> tên tham số của model đã nạp (khớp đuôi layers.N....)
    tail = mod[mod.index("layers."):] + ".weight"; c = [n for n in params if n.endswith(tail) and ("." + tail in n or n == tail)]
    assert len(c) == 1, (mod, c[:3]); return c[0]
delta = {}
for lw, path in zip(w, a.loras):
    cfg = json.load(open(os.path.join(path, "adapter_config.json"))); assert not cfg.get("use_rslora") and not cfg.get("use_dora")
    sc = cfg["lora_alpha"] / cfg["r"]; sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    mods = sorted({re.sub(r"\.lora_[AB]\.weight$", "", k).replace("base_model.model.", "", 1) for k in sd})
    for m in mods:
        A = sd[f"base_model.model.{m}.lora_A.weight"].float(); B = sd[f"base_model.model.{m}.lora_B.weight"].float()
        t = target(m); d = (B @ A) * (sc * lw)
        delta[t] = delta[t] + d if t in delta else d
    print(f"{path}: {len(mods)} module, scale {sc}", flush=True)
with torch.no_grad():
    for t, d in delta.items(): params[t].copy_((params[t].float() + d).to(torch.bfloat16))
model.save_pretrained(a.out, safe_serialization=True); AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
def sha(p):
    h = hashlib.sha256(); f = open(os.path.join(p, "adapter_model.safetensors"), "rb")
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
json.dump({"formula": "W = W0 + sum_i w_i * dW_i (lowmem, cộng delta LoRA trực tiếp)", "base": a.base, "loras": a.loras, "weights": w, "sum_w": sum(w),
           "adapter_sha256": {p: sha(p) for p in a.loras}}, open(os.path.join(a.out, "merge_recipe.json"), "w"), indent=1)
print("soup ->", a.out, len(delta), "tensor được cộng;", sum(p.numel() for p in model.parameters()) / 1e9, "B params")
