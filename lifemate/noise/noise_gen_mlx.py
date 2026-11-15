"""Kênh nhiễu ASR đã học (Qwen3-4B-Instruct-2507 + LoRA MLX ckpt_mac/noise1200) chạy bằng MLX trên Mac: câu sạch -> transcript giả kiểu PhoWhisper (P) / Gipformer (G).
Cùng định dạng prompt với noise_gen.py (vLLM). python noise/noise_gen_mlx.py in.jsonl out.jsonl ../ckpt_mac/noise1200 1.0"""
import json, os, sys
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
inp, out, adapter, temp = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
mx.random.seed(0)
model, tok = load(os.environ.get("QMODEL", "Qwen/Qwen3-4B-Instruct-2507"), adapter_path=adapter)
sampler = make_sampler(temp=temp, top_p=0.95)
done = {json.loads(l)["t"] for l in open(out)} if os.path.exists(out) else set()
texts = [t for t in dict.fromkeys(json.loads(l)["t"] for l in open(inp)) if t not in done]
with open(out, "a") as f:
    for i, t in enumerate(texts):
        r = {"t": t}
        for tag in "PG":
            o = generate(model, tok, prompt=f"<asr {tag}>\n{t}\n=>", max_tokens=160, sampler=sampler, verbose=False)
            r[tag] = [o.replace("<|endoftext|>", "\n").split("\n<asr")[0].strip().split("\n")[0].strip()]
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        if i % 50 == 0: print(i, len(texts), r["P"][0][:80], "|", r["G"][0][:80], flush=True)
print("done", len(texts))
