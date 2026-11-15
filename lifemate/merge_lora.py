"""Gộp LoRA vào model gốc -> thư mục model đầy đủ (bf16) cho vLLM/Docker."""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--lora", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
m = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, a.lora).merge_and_unload()
m.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("merged ->", a.out, sum(p.numel() for p in m.parameters()) / 1e9, "B params")
