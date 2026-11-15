"""Sinh G quỹ đạo cho mỗi prompt bằng vLLM (mỗi quỹ đạo một ToolEnv riêng — chỉ lúc train/đo, không phải bài nộp), chấm phần thưởng kiểm chứng được.
--T 0 --G 1 = chế độ đánh giá (greedy). python rl/sample.py --model M --pool P --G 8 --T 0.8 --out R.jsonl"""
import argparse, json, sys, time, random
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import common_rl as C
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--G", type=int, default=8); ap.add_argument("--T", type=float, default=0.8); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gpu_mem", type=float, default=0.85); ap.add_argument("--pids"); ap.add_argument("--batch", type=int, default=512)
a = ap.parse_args()
pool = [json.loads(l) for l in open(a.pool)]
if a.pids: keep = set(open(a.pids).read().split()); pool = [e for e in pool if e["pid"] in keep]
if a.n: random.Random(a.seed).shuffle(pool); pool = pool[:a.n]
from vllm import LLM, SamplingParams
llm = LLM(model=a.model, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True, seed=0)
tok = llm.get_tokenizer(); t0 = time.time()
with open(a.out, "w") as fo:
    for b0 in range(0, len(pool), max(1, a.batch // a.G)):
        grp = pool[b0: b0 + max(1, a.batch // a.G)]
        eps = [(e, k, C.new_episode(e)) for e in grp for k in range(a.G)]; step = 0
        while True:
            act = [(e, k, ep) for e, k, ep in eps if not ep.done]
            if not act: break
            ps, sps, ready = [], [], []
            for e, k, ep in act:
                p = ep.prompt()
                if len(tok.encode(p, add_special_tokens=False)) + 768 > 16384: ep.done = True; continue
                ps.append(p); ready.append(ep)
                sps.append(SamplingParams(temperature=a.T, top_p=1.0, max_tokens=768, stop=["<|im_end|>"], skip_special_tokens=False, seed=C.seed_of(e["pid"], k, step, a.seed)))
            if not ps: continue
            for ep, r in zip(ready, llm.generate(ps, sps, use_tqdm=False)): C.feed(ep, r.outputs[0].text)
            step += 1
        for e, k, ep in eps:
            rw, ok, f1, calls = C.reward(e, ep, e["gold_hash"])
            fo.write(json.dumps({"pid": e["pid"], "k": k, "split": e["split"], "reward": rw, "hash_ok": ok, "f1": round(f1, 4), "tool_calls": calls,
                                 "segments": C.segments(ep)}, ensure_ascii=False) + "\n")
        fo.flush(); print(f"[sample] {min(len(pool), b0 + len(grp))}/{len(pool)} prompt, {time.time()-t0:.0f}s", flush=True)
rows = [json.loads(l) for l in open(a.out)]; by = {}
for r in rows: by.setdefault(r["pid"], []).append(r["reward"])
mixed = sum(1 for v in by.values() if max(v) - min(v) > 1e-6)
print("[sample] SUMMARY", json.dumps({"n_prompt": len(by), "G": a.G, "T": a.T, "mean_reward": round(100 * sum(r["reward"] for r in rows) / len(rows), 2),
      "pass_any": round(100 * sum(max(v) >= 0.999 for v in by.values()) / len(by), 2), "mixed_groups": mixed, "sec": round(time.time() - t0)}), flush=True)
