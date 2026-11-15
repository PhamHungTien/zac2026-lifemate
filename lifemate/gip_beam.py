"""Gipformer 1.5 (sherpa-onnx, modified_beam_search) với max_active_paths tuỳ chọn (mặc định sherpa = 4) cho một split; ghi {audio: text thường}.
python gip_beam.py --split public_test --paths 8 --out ../asr/pub_gip_p8.json"""
import argparse, json, sys, time
import sherpa_onnx, soundfile as sf
from common import load_split, ROOT
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="public_test"); ap.add_argument("--paths", type=int, default=8); ap.add_argument("--out", required=True)
ap.add_argument("--gip_dir", default="../asr_models/gipformer15"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--ids")
a = ap.parse_args(); D = a.gip_dir
rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{D}/encoder.onnx", decoder=f"{D}/decoder.onnx", joiner=f"{D}/joiner.onnx", tokens=f"{D}/tokens.txt",
    num_threads=a.threads, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search", max_active_paths=a.paths)
ids = set(open(a.ids).read().split()) if a.ids else None; rels = []
for x in load_split(a.split):
    if ids and x["id"] not in ids: continue
    rels.append(x["audio"]); rels += [h["audio"] for h in x.get("history", []) if h["role"] == "user"]
out = {}; t0 = time.time()
for r in dict.fromkeys(rels):
    w, sr = sf.read(str(ROOT / a.split / r), dtype="float32"); w = w.mean(1) if w.ndim > 1 else w
    s = rec.create_stream(); s.accept_waveform(sr, w); rec.decode_stream(s); out[r] = s.result.text.strip().lower()
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=0); print(f"{len(out)} câu, {time.time()-t0:.0f}s")
