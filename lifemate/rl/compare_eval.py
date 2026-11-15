"""So sánh cặp hai lần đánh giá sample.py (T=0, G=1) theo tag — v2 (06/11): ASSERT đủ tập ID duy nhất kỳ vọng (từ pool) ở cả hai file,
không trùng ID; báo score, hash_ok, số mẫu tăng/giảm (bất kỳ), fixed/broken (|Δ|>0,5), CI95 bootstrap ghép cặp.
python rl/compare_eval.py POOL.jsonl EVAL_A.jsonl EVAL_B.jsonl  → JSON (exit 2 nếu thiếu/thừa/trùng ID)"""
import json, sys, random, collections as C
pool = {}
for l in open(sys.argv[1]):
    e = json.loads(l); assert e["pid"] not in pool, f"pool trùng {e['pid']}"; pool[e["pid"]] = e.get("tag", "?")
def load(f):
    d = {}
    for l in open(f):
        r = json.loads(l)
        if r["pid"] in d: print(json.dumps({"error": f"trùng ID {r['pid']} trong {f}"})); sys.exit(2)
        d[r["pid"]] = r
    miss, extra = set(pool) - set(d), set(d) - set(pool)
    if miss or extra: print(json.dumps({"error": f"{f}: thiếu {len(miss)} thừa {len(extra)} ID so với pool", "miss": sorted(miss)[:5], "extra": sorted(extra)[:5]})); sys.exit(2)
    return d
A, B = load(sys.argv[2]), load(sys.argv[3])
by = C.defaultdict(list)
for p in pool: by[pool[p]].append((A[p], B[p]))
out = {}
for t, v in sorted(by.items()):
    d = [b["reward"] - a["reward"] for a, b in v]; n = len(d); rng = random.Random(0); bs = []
    for _ in range(2000): bs.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    bs.sort()
    out[t] = {"n": n, "base": round(100 * sum(a["reward"] for a, _ in v) / n, 2), "cand": round(100 * sum(b["reward"] for _, b in v) / n, 2),
              "delta": round(100 * sum(d) / n, 2), "ci95": [round(100 * bs[50], 2), round(100 * bs[1949], 2)],
              "hash_ok": [round(100 * sum(a.get("hash_ok", False) for a, _ in v) / n, 1), round(100 * sum(b.get("hash_ok", False) for _, b in v) / n, 1)],
              "up": sum(1 for x in d if x > 1e-9), "down": sum(1 for x in d if x < -1e-9),
              "fixed": sum(1 for x in d if x > 0.5), "broken": sum(1 for x in d if x < -0.5)}
print(json.dumps(out, ensure_ascii=False))
