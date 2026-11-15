"""ASR: chạy các model ứng viên (transformers, MPS) trên audio, ghi {audio_path: text}; đo WER nếu có transcript."""
import json, argparse, time, re, unicodedata, random
from pathlib import Path
import numpy as np, soundfile as sf, torch
from common import ROOT, load_split

def norm_text(s):
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())

def collect(split, with_history=True, ids=None):
    out = []  # (audio_rel, ref)
    for it in load_split(split):
        if ids is not None and it["id"] not in ids: continue
        out.append((it["audio"], it.get("audio_text")))
        if with_history:
            for h in it["history"]:
                if h["role"] == "user": out.append((h["audio"], h.get("audio_text")))
    return out

def load_wav(split, rel):
    a, sr = sf.read(str(ROOT / split / rel), dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    assert sr == 16000, sr
    return a

class WhisperHF:
    def __init__(self, name, dev, beams=1):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.p = WhisperProcessor.from_pretrained(name)
        self.m = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
        self.dev = dev; self.beams = beams
    @torch.no_grad()
    def __call__(self, wavs):
        f = self.p(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(self.dev, torch.float16)
        self.m.generation_config.forced_decoder_ids = None
        ids = self.m.generate(f, language="vi", task="transcribe", num_beams=self.beams, do_sample=False, max_new_tokens=200)
        return [t.strip() for t in self.p.batch_decode(ids, skip_special_tokens=True)]

class QwenASR:
    def __init__(self, name, dev):
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        try:
            from transformers import Qwen3ASRForConditionalGeneration as M
        except Exception:
            M = AutoModelForSpeechSeq2Seq
        self.p = AutoProcessor.from_pretrained(name)
        self.m = M.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev).eval(); self.dev = dev
    @torch.no_grad()
    def __call__(self, wavs):
        outs = []
        for w in wavs:
            if hasattr(self.p, "apply_transcription_request"):
                inp = self.p.apply_transcription_request(audio=w, language="Vietnamese")
            else:
                inp = self.p(audio=w, sampling_rate=16000, return_tensors="pt")
            inp = {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in dict(inp).items()}
            if "input_features" in inp: inp["input_features"] = inp["input_features"].to(torch.bfloat16)
            ids = self.m.generate(**inp, max_new_tokens=200, do_sample=False)
            n = inp["input_ids"].shape[1] if "input_ids" in inp else 0
            t = self.p.batch_decode(ids[:, n:], skip_special_tokens=True)[0]
            if hasattr(self.p, "decode_transcription"):
                try: t = self.p.decode_transcription(ids[:, n:])[0]
                except Exception: pass
            outs.append(t.strip())
        return outs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--ids"); ap.add_argument("--beams", type=int, default=1); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    eng = QwenASR(a.model, dev) if "ASR" in a.model else WhisperHF(a.model, dev, a.beams)
    items = collect(a.split, ids=set(open(a.ids).read().split()) if a.ids else None)
    if a.n:
        random.Random(a.seed).shuffle(items); items = items[:a.n]
    res = {}; t0 = time.time()
    for i in range(0, len(items), a.bs):
        b = items[i:i + a.bs]
        txt = eng([load_wav(a.split, r) for r, _ in b])
        for (r, _), t in zip(b, txt): res[r] = t
        if i % (a.bs * 10) == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=0)
    refs = [(r, ref) for r, ref in items if ref]
    if refs:
        import jiwer
        R = [norm_text(ref) for r, ref in refs]; H = [norm_text(res[r]) for r, _ in refs]
        print(f"{a.model}: WER={100*jiwer.wer(R,H):.2f}  CER={100*jiwer.cer(R,H):.2f}  n={len(refs)}  {(time.time()-t0)/len(items):.2f}s/utt")
