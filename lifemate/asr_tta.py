"""E72: ASR với biến đổi tốc độ lúc suy luận (test-time augmentation): đổi tốc độ audio (resample) rồi chép bằng CÙNG model → transcript khác để bỏ phiếu.
python asr_tta.py --model ../docker/models/asr --split public_test --ids ../splits_public.txt --speed 0.9 --beams 1 --out ../asr/pub_tta09_b1.json"""
import argparse, json, time, numpy as np, librosa, torch
from asr import collect, load_wav, WhisperHF
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--split", default="public_test"); ap.add_argument("--ids"); ap.add_argument("--speed", type=float, required=True)
ap.add_argument("--beams", type=int, default=1); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", required=True); a = ap.parse_args()
items = collect(a.split, ids=set(open(a.ids).read().split()) if a.ids else None)
eng = WhisperHF(a.model, "cuda", beams=a.beams); out = {}; t0 = time.time()
for i in range(0, len(items), a.bs):
    b = items[i:i + a.bs]
    wavs = [librosa.resample(load_wav(a.split, r), orig_sr=16000, target_sr=int(16000 / a.speed)) for r, _ in b]  # phát ở 16k → nhanh/chậm hơn speed lần
    for (r, _), t in zip(b, eng(wavs)): out[r] = t
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=0)
print(len(out), f"{time.time()-t0:.0f}s")
