"""'Model soup' của các LoRA cùng model gốc: W = W0 + sum_i w_i * (W_i - W0), W_i = W0 + ΔW_i (LoRA đã gộp).
Với các trọng số cộng lại bằng 1, kết quả trùng với trung bình trọng số các model đã gộp (bản cũ). Không thêm tham số.
(Bản cũ tính sum_i w_i * W_i, nên một model với --weights 0.5 cho 0.5*W chứ không phải W0 + 0.5*ΔW.)
python soup_lora.py --base Qwen/Qwen3.5-4B --loras A B [--weights 0.5 0.5] --out DIR"""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--loras", nargs="+", required=True)
ap.add_argument("--weights", nargs="*", type=float); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="nơi cộng delta (GPU nhanh hơn CPU ~10 lần)")
a = ap.parse_args(); w = a.weights or [1.0 / len(a.loras)] * len(a.loras); dev = a.device
base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
sd0 = {k: v.to(dev).float() for k, v in base.state_dict().items()}
acc = {k: v.clone() for k, v in sd0.items()}
for lw, path in zip(w, a.loras):
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(dev)
    m = PeftModel.from_pretrained(m, path).merge_and_unload()
    for k, v in m.state_dict().items(): acc[k] += lw * (v.float() - sd0[k])
    del m; torch.cuda.empty_cache() if dev == "cuda" else None
base.load_state_dict({k: v.to(torch.bfloat16).cpu() for k, v in acc.items()})
base.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
import json as _j, hashlib as _h, os as _o
def _sha(p):
    h = _h.sha256(); f = open(_o.path.join(p, "adapter_model.safetensors"), "rb")
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
_j.dump({"formula": "W = W0 + sum_i w_i * (W_i - W0)", "base": a.base, "loras": a.loras, "weights": w, "sum_w": sum(w), "device": dev,
         "adapter_sha256": {p: _sha(p) for p in a.loras}}, open(_o.path.join(a.out, "merge_recipe.json"), "w"), indent=1)
print("soup ->", a.out, list(zip(a.loras, w)), sum(p.numel() for p in base.parameters()) / 1e9, "B params")
