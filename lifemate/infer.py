"""Pipeline cuối (Docker): /data -> ASR -> agent (vLLM) -> result/submission.jsonl
Chế độ mặc định 'seq': xử lý TỪNG mẫu (ASR các câu của mẫu + vòng agent), đo thời gian từng mẫu, ngưỡng an toàn per-sample.
python infer.py --data /data --asr_model /app/models/asr --llm /app/models/llm --out /app/result/submission.jsonl"""
import os, sys, json, time, argparse, random, gc, statistics, math, traceback
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def seed_all(s=0):
    import numpy as np, torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False   # cùng cấu hình với notebook (PhoWhisper conv fp16 qua cuDNN)

class ASR:
    def __init__(self, model_dir, beams=1):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch; self.beams = beams
        self.proc = WhisperProcessor.from_pretrained(model_dir)
        self.m = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float16).cuda().eval()
        self.m.generation_config.forced_decoder_ids = None
    def load(self, path):
        import soundfile as sf
        a, sr = sf.read(path, dtype="float32")
        if a.ndim > 1: a = a.mean(1)
        if sr != 16000:
            import librosa; a = librosa.resample(a, orig_sr=sr, target_sr=16000)
        return a[:16000 * 30]
    def _gen(self, paths):
        with self.torch.no_grad():
            f = self.proc.feature_extractor([self.load(p) for p in paths], sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
            ids = self.m.generate(f, language="vi", task="transcribe", num_beams=self.beams, do_sample=False, max_new_tokens=200)
        return [t.strip() for t in self.proc.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    def __call__(self, paths, bs=4):
        """Theo lô tối đa bs câu: cache cross-attention của beam search tỉ lệ với (số câu × beams) — một mẫu có tới 13 audio ×5 beam
        ≈ 16 GB đã gây OOM khi chung GPU với vLLM (v2test 06/11). Đặc trưng mel luôn đệm 30 s nên chia lô không đổi đầu vào encoder.
        OOM → chạy lại từng câu. Bước chạy lại nằm NGOÀI khối except: trong except, traceback còn giữ tensor của lô vừa lỗi nên bộ nhớ
        chưa được trả (FAQ PyTorch về xử lý OOM). Máy 24 GB (A30): lô 4 câu × 5 beam cần ~5 GB, sát phần bộ nhớ còn lại ngoài vLLM.
        Không OOM thì kết quả không đổi."""
        if not paths: return []
        out = []
        for i in range(0, len(paths), bs):
            ch = paths[i:i + bs]
            res = None
            try: res = self._gen(ch)
            except self.torch.cuda.OutOfMemoryError: pass
            if res is None:   # đã ra khỏi except: tensor của lô lỗi được giải phóng, gc + trả cache rồi mới chạy lại
                gc.collect(); self.torch.cuda.empty_cache()
                print(f"[infer] ASR hết bộ nhớ GPU với lô {len(ch)} câu -> chạy lại từng câu", flush=True)
                res = [self._gen([p])[0] for p in ch]
            out += res
        self.torch.cuda.empty_cache()
        return out

class Gipformer:
    """Gipformer 1.5 (68.6M) qua sherpa-onnx trên CPU — đúng cấu hình infer_onnx.py chính thức: fp32, 16 kHz, feature_dim 80, modified_beam_search."""
    def __init__(self, d, threads=4):
        import sherpa_onnx
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=f"{d}/encoder.onnx", decoder=f"{d}/decoder.onnx", joiner=f"{d}/joiner.onnx",
            tokens=f"{d}/tokens.txt", num_threads=threads, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search")
    def __call__(self, paths):
        import soundfile as sf
        out = []
        for p in paths:
            x, sr = sf.read(p, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
            s = self.rec.create_stream(); s.accept_waveform(sr, x); self.rec.decode_stream(s); out.append(s.result.text.strip().lower())
        return out

def resolve_data(data, split_arg=None):
    """/data có thể là CHÍNH thư mục split (vd /data/private_test.jsonl) hoặc thư mục cha chứa <split>/."""
    direct = [f[:-6] for f in sorted(os.listdir(data)) if f.endswith(".jsonl") and not f.startswith("sample_submission")
              and os.path.isdir(os.path.join(data, f[:-6] + "_environment"))]
    if direct:
        split = split_arg or direct[0]; root = "/tmp/zaic_root"; os.makedirs(root, exist_ok=True)
        link = os.path.join(root, split)
        if not os.path.exists(link): os.symlink(os.path.abspath(data), link)
        return root, split
    if split_arg: return data, split_arg
    # split = thư mục con có <split>_tools_catalog.json (+ <split>.jsonl) theo hướng dẫn BTC; nếu có nhiều, ưu tiên private_test > public_test
    cands = [d for d in sorted(os.listdir(data)) if os.path.isfile(os.path.join(data, d, f"{d}.jsonl")) and os.path.isfile(os.path.join(data, d, f"{d}_tools_catalog.json"))]
    if not cands: raise SystemExit(f"no <split>/<split>.jsonl + <split>_tools_catalog.json under {data}")
    split = next((p for p in ("private_test", "public_test") if p in cands), cands[0])
    print(f"[infer] data root {data}: splits {cands} -> {split}", flush=True)
    return data, split

class Pipeline:
    """Nạp ASR (PhoWhisper GPU + Gipformer CPU) + LLM (vLLM) một lần; predict(item) xử lý TỪNG mẫu với đúng một ToolEnv.
    Dùng chung cho infer.py/predict.py và predict_notebook.ipynb (BTC yêu cầu điểm jupyter_submission == submission)."""
    def __init__(self, a):
        self.a = a; T0 = time.time(); seed_all(0)
        import common; self.common = common
        self.root, self.split = resolve_data(a.data, a.split); common.set_root(self.root)
        self.catalog, _ = common.load_catalog(self.split)
        self.asr = ASR(a.asr_model, a.asr_beams)
        self.gip = Gipformer(a.gip_model, a.gip_threads) if a.gip_model else None
        if self.gip is not None:
            import prompt as _pr; _pr.enable_dual()
            print(f"[infer] chế độ hai bản nhận dạng: PhoWhisper + Gipformer ({a.gip_model})", flush=True)
        from vllm import LLM, SamplingParams
        # Qwen3.5 là model lai (lớp attention tuyến tính kiểu Mamba): mỗi chuỗi decode cần 1 khối cache Mamba khi chụp CUDA graph.
        # Mặc định max_num_seqs=256 làm vLLM lỗi khi bộ nhớ nhỏ; suy luận tuần tự chỉ cần vài chuỗi.
        try:
            self.llm = LLM(model=a.llm, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True, seed=0,
                           max_num_seqs=a.max_num_seqs, enforce_eager=True)  # tất định: không compile/autotune (E105)
        except Exception:
            # predict.sh retries this startup phase only. No sample environment exists yet.
            import traceback
            traceback.print_exc()
            raise SystemExit(75) from None
        self.sp = SamplingParams(temperature=0.0, max_tokens=768, stop=["<|im_end|>"], skip_special_tokens=False, seed=0)
        self.tok = self.llm.get_tokenizer()
        self.sp0 = SamplingParams(temperature=0.0, max_tokens=768, stop=["<|im_end|>"], skip_special_tokens=False, seed=0, logprobs=20) if a.rescue > 0 else self.sp
        self.TC = self.tok.encode("<tool_call>", add_special_tokens=False)[0]
        self.max_prompt = 0
        self._warmup()
        self.t_load = time.time() - T0
        print(f"[infer] load model: {self.t_load:.1f}s", flush=True)

    def _warmup(self):
        """Chạy thử trước khi xử lý mẫu (tính vào thời gian nạp model, không vào thời gian từng mẫu). Trên GPU chạy lần đầu (vd RTX 5090, sm_120)
        vLLM/FlashInfer/Triton biên dịch kernel ở lượt sinh thật đầu tiên (đo được ~50 s ở mẫu đầu). Hai lượt sinh giả (prefill + decode, rồi nhánh
        trúng prefix cache) kích hoạt việc biên dịch; sau đó xoá prefix cache để mẫu đầu tiên tính lại từ đầu như mọi mẫu — kết quả không đổi."""
        t = time.time()
        try:
            import prompt as _pr
            from agent import render_chat
            from vllm import SamplingParams
            tools = "\n".join(_pr.render_tool(x) for x in list(self.catalog.values())[:40])
            msgs = [{"role": "system", "content": _pr.SYSTEM_RULES + "\n" + tools},
                    {"role": "user", "content": _pr.dual_text("xin chào, hôm nay thời tiết thế nào", "xin chào hôm nay thời tiết thế nào")}]
            sp = SamplingParams(temperature=0.0, max_tokens=48, seed=0)
            p1 = render_chat(msgs)
            o = self.llm.generate([p1], sp, use_tqdm=False)[0].outputs[0].text
            self.llm.generate([p1 + o + "<|im_end|>\n<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n"], sp, use_tqdm=False)
            self.llm.reset_prefix_cache()
            print(f"[infer] warmup: {time.time() - t:.1f}s", flush=True)
        except Exception as e:
            print(f"[infer] warmup bỏ qua ({type(e).__name__}: {e})", flush=True)

    def items(self):
        return self.common.load_split(self.split)

    def predict(self, it):
        """-> (dòng kết quả {id, tool_calls, state_hash, time(ms)}, bản ghi thời gian). Dùng chung cho predict.py và notebook.
        Lưới an toàn từng mẫu: lỗi bất thường ở một mẫu (vd hết bộ nhớ GPU trên máy 24 GB) không được làm dừng cả lượt chạy.
        Lỗi -> dọn bộ nhớ, huỷ yêu cầu vLLM còn dở, chạy lại mẫu đó một lần với ToolEnv mới; vẫn lỗi -> ghi dòng không gọi tool
        (state_hash của môi trường ban đầu). Không lỗi thì trả đúng kết quả của _predict_once. time tính từ lần thử đầu."""
        t0 = time.perf_counter()
        try:
            return self._predict_once(it)
        except Exception:
            err = traceback.format_exc()
        self._recover(it.get("id"), err, "chạy lại mẫu một lần")
        try:
            line, rec = self._predict_once(it)
        except Exception:
            self._recover(it.get("id"), traceback.format_exc(), "ghi dòng không gọi tool")
            try: h = self.common.tool_env(self.split, it["id"]).get_state_hash()
            except Exception: h = ""
            line = {"id": it["id"], "tool_calls": [], "state_hash": h, "time": 0}
            rec = {"id": it["id"], "sec": 0.0, "asr_sec": 0.0, "steps": 0, "n_audio": 0, "cut_by_budget": False, "failed": True}
        rec["retried"] = True
        ms = int((time.perf_counter() - t0) * 1000); line["time"] = ms; rec["sec"] = round(ms / 1000, 3)
        return line, rec

    def _recover(self, sid, err, action):
        """Dọn sau lỗi: huỷ mọi yêu cầu vLLM chưa xong (LLM.generate trả về MỌI yêu cầu đã xong, kể cả yêu cầu cũ còn treo), gc + trả cache GPU."""
        print(f"[infer] LỖI ở mẫu {sid} -> {action}\n{err}", flush=True)
        try:
            eng = self.llm.llm_engine; ids = list(eng.output_processor.request_states.keys())
            if ids: eng.abort_request(ids, internal=True)
        except Exception as e:
            print(f"[infer] không huỷ được yêu cầu vLLM còn dở ({type(e).__name__}: {e})", flush=True)
        gc.collect()
        try: self.asr.torch.cuda.empty_cache()
        except Exception: pass

    def _predict_once(self, it):
        """Một mẫu: ASR các câu -> vòng agent (vLLM) trên đúng một ToolEnv. time đo từ trước khi đọc audio."""
        from agent_batch import Episode
        from agent import parse_calls
        a, common, root, split = self.a, self.common, self.root, self.split
        t1 = time.perf_counter(); ts = time.time()
        hist_audio = [h["audio"] for h in it.get("history", []) if h["role"] == "user" and h.get("audio")]
        paths = [os.path.join(root, split, p) for p in hist_audio + [it["audio"]]]
        texts = self.asr(paths)
        if self.gip is not None:
            import prompt as _pr; texts = [_pr.dual_text(t1_, t2_) for t1_, t2_ in zip(texts, self.gip(paths))]
        t_asr = time.time() - ts
        ep = Episode(it, common.tool_env(split, it["id"]), self.catalog, texts[:-1], texts[-1] if texts else "", allow_write_repeat=a.allow_write_repeat)
        steps = 0; cut = False
        while not ep.done:
            p = ep.prompt(); self.max_prompt = max(self.max_prompt, len(self.tok.encode(p)))
            r0 = self.llm.generate([p], self.sp0 if steps == 0 else self.sp, use_tqdm=False)[0].outputs[0]; o = r0.text
            if steps == 0 and a.rescue > 0 and not parse_calls(o, self.catalog):
                lp0 = r0.logprobs[0] if r0.logprobs else {}
                if self.TC in lp0 and math.exp(lp0[self.TC].logprob) >= a.rescue:
                    o = "<tool_call>" + self.llm.generate([p + "<tool_call>"], self.sp, use_tqdm=False)[0].outputs[0].text
            ep.feed(o); steps += 1
            if time.time() - ts > a.budget and not ep.done: cut = True; break
        calls, h = ep.env.get_tool_calls(), ep.env.get_state_hash()
        ms = int((time.perf_counter() - t1) * 1000)
        line = {"id": it["id"], "tool_calls": calls, "state_hash": h, "time": ms}
        rec = {"id": it["id"], "sec": round(ms / 1000, 3), "asr_sec": round(t_asr, 3), "steps": steps, "n_audio": len(texts), "cut_by_budget": cut}
        return line, rec

def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data"); ap.add_argument("--split", default=None)
    ap.add_argument("--asr_model", default="/app/models/asr"); ap.add_argument("--llm", default="/app/models/llm")
    ap.add_argument("--out", default="/app/result/submission.jsonl"); ap.add_argument("--gpu_mem", type=float, default=0.60)
    ap.add_argument("--asr_beams", type=int, default=int(os.environ.get("ASR_BEAMS", "1")))
    ap.add_argument("--budget", type=float, default=25.0, help="ngưỡng giây/mẫu: quá thì dừng vòng agent của mẫu đó")
    ap.add_argument("--allow_write_repeat", type=int, default=0); ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_num_seqs", type=int, default=int(os.environ.get("MAX_NUM_SEQS", "16")))
    ap.add_argument("--gip_model", default=os.environ.get("GIP_MODEL", ""), help="thư mục Gipformer; rỗng = chỉ PhoWhisper (chế độ cũ)")
    ap.add_argument("--gip_threads", type=int, default=int(os.environ.get("GIP_THREADS", "4")))
    ap.add_argument("--rescue", type=float, default=float(os.environ.get("RESCUE", "0")), help="bước 1 không gọi tool mà P(<tool_call>)>=ngưỡng -> sinh lại với tiền tố <tool_call>")
    return ap

def main(argv=None, defaults=None):
    ap = build_parser()
    if defaults: ap.set_defaults(**defaults)
    a = ap.parse_args(argv)
    T0 = time.time()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as _t: pass   # kiểm tra quyền ghi sớm: lỗi thì dừng ngay
    P = Pipeline(a)
    items = P.items()
    if a.n: items = items[:a.n]
    print(f"[infer] split={P.split} n={len(items)} root={P.root} beams={a.asr_beams}", flush=True)
    timing = []; tp0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            line, rec = P.predict(it)
            f.write(json.dumps(line, ensure_ascii=False) + "\n"); f.flush(); timing.append(rec)
    secs = sorted(t["sec"] for t in timing)
    q = lambda p: secs[min(len(secs) - 1, int(p * len(secs)))]
    summ = {"n": len(secs), "load_sec": round(P.t_load, 1), "predict_sec": round(time.time() - tp0, 1), "total_sec": round(time.time() - T0, 1), "p50": q(0.5), "p95": q(0.95), "max": secs[-1],
            "mean": round(statistics.mean(secs), 3), "n_over_30s": sum(s > 30 for s in secs), "n_cut_by_budget": sum(t["cut_by_budget"] for t in timing),
            "max_prompt_tokens": P.max_prompt, "max_model_len": a.max_len,
            "n_retried": sum(bool(t.get("retried")) for t in timing), "n_failed": sum(bool(t.get("failed")) for t in timing)}
    with open(os.path.join(os.path.dirname(a.out) or ".", "timing.jsonl"), "w") as tf:
        for t in timing: tf.write(json.dumps(t) + "\n")
        tf.write(json.dumps({"summary": summ}) + "\n")
    print(f"[infer] predict: {len(secs)} mẫu, {summ['predict_sec']}s, trung bình {summ['mean']*1000:.0f} ms/mẫu", flush=True)
    print("[infer] TIMING", json.dumps(summ), flush=True)

if __name__ == "__main__":
    main()
