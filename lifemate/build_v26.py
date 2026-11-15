"""E75: v26 = v25 (dòng TRAIN chính thức) + 1 bản sao mỗi dòng với lời PhoWhisper thay bằng BIẾN THỂ cùng văn phong (ASR chéo fold: beam5 / tốc độ 0.9 / 1.1).
Chỉ thay những lượt có lời Pho khớp đúng xf_all (lượt ASR thật); nhãn giữ nguyên. Bỏ bản sao nếu không lượt nào đổi.
python build_v26.py --v25 ../sft/v25_train.jsonl --xf ../asr/xf_all.json --variants ../asr/xf2_b5.json ../asr/xf2_tta09.json ../asr/xf2_tta11.json --out ../sft/v26_train.jsonl"""
import argparse, json, random, re, hashlib
ap = argparse.ArgumentParser(); ap.add_argument("--v25", required=True); ap.add_argument("--xf", required=True); ap.add_argument("--variants", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=26); a = ap.parse_args()
N = lambda s: " ".join(s.split())
xf = json.load(open(a.xf)); t2a = {}
for au, t in xf.items(): t2a.setdefault(N(t), []).append(au)
V = [json.load(open(f)) for f in a.variants]; rng = random.Random(a.seed)
PAT = re.compile(r"(\[Nhận dạng 1 – PhoWhisper\] )([^\n]*)")
rows = [json.loads(l) for l in open(a.v25)]; st = {"v25": len(rows), "copies": 0, "utts_changed": 0, "utts_seen": 0}
with open(a.out, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in rows:
        ch = 0; segs = []
        for s, m in r["segments"]:
            if m == 0:
                def rep(mo):
                    global ch
                    st["utts_seen"] += 1; aus = t2a.get(N(mo.group(2)))
                    if not aus or len(aus) > 1: return mo.group(0)
                    opts = [v[aus[0]] for v in V if aus[0] in v and N(v[aus[0]]) and N(v[aus[0]]) != N(mo.group(2))]
                    if not opts: return mo.group(0)
                    ch += 1; return mo.group(1) + rng.choice(opts).strip()
                s = PAT.sub(rep, s)
            segs.append([s, m])
        if ch: st["copies"] += 1; st["utts_changed"] += ch; f.write(json.dumps({"id": r["id"] + "_v26", "segments": segs}, ensure_ascii=False) + "\n")
st["md5"] = hashlib.md5(open(a.out, "rb").read()).hexdigest(); print("V26", json.dumps(st))
