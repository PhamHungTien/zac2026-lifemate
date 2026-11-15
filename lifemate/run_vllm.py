"""Chạy agent trên GPU bằng vLLM, batch mọi mẫu theo từng bước. Ghi submission + trace; chấm nếu có label."""
import json, argparse, time
from pathlib import Path
from common import load_split, load_catalog, tool_env, set_root
from agent_batch import Episode

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train"); ap.add_argument("--model", required=True); ap.add_argument("--lora")
    ap.add_argument("--ids"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--asr")
    ap.add_argument("--out", required=True); ap.add_argument("--root"); ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_len", type=int, default=16384)
    ap.add_argument("--allow_write_repeat", type=int, default=0); ap.add_argument("--vote", type=int, default=1, help="số phiếu mỗi bước (1 = greedy)"); ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--ask_force", type=float, default=0.0, help="trước call GHI đầu tiên của mỗi lượt: nếu P(tên tool bắt đầu bằng 'sys') >= ngưỡng thì ép sys.ask_missing_info (>1 = chỉ log)")
    ap.add_argument("--rescue", type=float, default=0.0, help="bước 1: nếu model không gọi tool nhưng P(<tool_call>) ở token đầu >= ngưỡng thì sinh lại với tiền tố <tool_call>")
    ap.add_argument("--asr2", help="transcript ASR thứ hai (C: hai bản nhận dạng, ghi rõ nguồn)"); ap.add_argument("--asr_names", default="PhoWhisper,Gipformer")
    a = ap.parse_args()
    if a.root: set_root(a.root)


    catalog, _ = load_catalog(a.split)
    items = load_split(a.split)
    if a.ids: keep = set(open(a.ids).read().split()); items = [x for x in items if x["id"] in keep]
    if a.n: items = items[:a.n]
    asr = json.load(open(a.asr)) if a.asr else None
    asr2 = json.load(open(a.asr2)) if a.asr2 else None
    if asr2:
        import prompt as _pr; _pr.enable_dual()
        n1, n2 = a.asr_names.split(",")
        def dual(au, fb): return _pr.dual_text(asr.get(au, fb), asr2.get(au, fb), n1, n2)
    def texts(it):
        if asr2 is not None: return [dual(h["audio"], h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"], dual(it["audio"], "")
        if asr is None: return [h.get("audio_text", "") for h in it["history"] if h["role"] == "user"], it["audio_text"]
        return [asr.get(h["audio"], "") for h in it["history"] if h["role"] == "user"], asr.get(it["audio"], "")

    t0 = time.time()
    eps = []
    for it in items:
        ut, rt = texts(it)
        eps.append(Episode(it, tool_env(a.split, it["id"]), catalog, ut, rt, allow_write_repeat=a.allow_write_repeat))
    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True, seed=0)
    if a.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=128)
    llm = LLM(**kw)
    lora_req = LoRARequest("a", 1, a.lora) if a.lora else None
    sp = SamplingParams(temperature=0.0, max_tokens=768, stop=["<|im_end|>"], skip_special_tokens=False)
    sp0 = SamplingParams(temperature=0.0, max_tokens=768, stop=["<|im_end|>"], skip_special_tokens=False, logprobs=20) if a.rescue > 0 else sp
    tc_ids = llm.get_tokenizer().encode("<tool_call>", add_special_tokens=False); TC = tc_ids[0]
    print("tool_call token ids:", tc_ids, flush=True)
    rescue_log = {}; ask_log = {}
    tok = llm.get_tokenizer(); import math
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    NAME_KEY = '"name": "'

    t0 = time.time()
    step = 0
    while True:
        act = [e for e in eps if not e.done]
        if not act: break
        prompts = [e.prompt() for e in act]
        outs = llm.generate(prompts, sp0 if step == 0 else sp, lora_request=lora_req, use_tqdm=False)
        texts_out = [o.outputs[0].text for o in outs]
        if step == 0 and a.rescue > 0:
            from agent import parse_calls as _pc
            idx = []
            for i, (e, o) in enumerate(zip(act, outs)):
                if _pc(texts_out[i], catalog): continue
                lp0 = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                p = float(__import__("math").exp(lp0[TC].logprob)) if TC in lp0 else 0.0
                rescue_log[e.item["id"]] = p
                if p >= a.rescue: idx.append(i)
            if idx:
                o2 = llm.generate([prompts[i] + "<tool_call>" for i in idx], sp, lora_request=lora_req, use_tqdm=False)
                for i, o in zip(idx, o2): texts_out[i] = "<tool_call>" + o.outputs[0].text
            print(f"rescue: {len(rescue_log)} không gọi tool ở bước 1, sinh lại {len(idx)}", flush=True)
        if a.ask_force > 0:
            from agent import parse_calls as _pc2
            cand = []
            for i, t in enumerate(texts_out):
                calls = _pc2(t, catalog)
                wi = next((k for k, c in enumerate(calls) if catalog.get(c["name"], {}).get("kind") == "write"), None)
                if wi is None: continue
                pos = -1
                for _ in range(wi + 1): pos = t.find("<tool_call>", pos + 1)
                j = t.find(NAME_KEY, pos) if pos >= 0 else -1
                if j < 0: continue
                cand.append((i, t[:j + len(NAME_KEY)]))
            if cand:
                o1 = llm.generate([prompts[i] + pre for i, pre in cand], sp1, lora_request=lora_req, use_tqdm=False)
                force = []
                for (i, pre), o in zip(cand, o1):
                    lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                    p = sum(math.exp(v.logprob) for tid, v in lp.items() if tok.decode([tid]).startswith("sys"))
                    ask_log.setdefault(act[i].item["id"], []).append(round(p, 4))
                    if p >= a.ask_force: force.append((i, pre))
                if force:
                    o2 = llm.generate([prompts[i] + pre + 'sys.ask_missing_info"' for i, pre in force], sp, lora_request=lora_req, use_tqdm=False)
                    for (i, pre), o in zip(force, o2): texts_out[i] = pre + 'sys.ask_missing_info"' + o.outputs[0].text
                print(f"ask_force: {len(cand)} lượt có call ghi, ép ask {len(force)}", flush=True)
        if a.vote > 1:
            from agent import parse_calls
            spv = SamplingParams(temperature=a.temp, top_p=0.95, max_tokens=400, stop=["<|im_end|>"], skip_special_tokens=False, n=a.vote - 1, seed=1234)
            outs_v = llm.generate(prompts, spv, lora_request=lora_req, use_tqdm=False)
            for e, o, ov in zip(act, outs, outs_v):
                cands = [o.outputs[0].text] + [x.text for x in ov.outputs]
                keys = [json.dumps(parse_calls(t, catalog), sort_keys=True, ensure_ascii=False) for t in cands]
                cnt = {}
                for kk in keys: cnt[kk] = cnt.get(kk, 0) + 1
                best = max(cnt.values())
                choice = next(i for i, kk in enumerate(keys) if cnt[kk] == best)  # hoà -> ưu tiên greedy (index 0)
                e.feed(cands[choice])
        else:
            for e, t in zip(act, texts_out): e.feed(t)
        step += 1; print(f"step {step}: {len(act)} active, {time.time()-t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    subs = {}
    with open(a.out, "w", encoding="utf-8") as f, open(a.out + ".trace.jsonl", "w", encoding="utf-8") as ft:
        for it, e in zip(items, eps):
            line = {"id": it["id"], "tool_calls": e.env.get_tool_calls(), "state_hash": e.env.get_state_hash()}
            subs[it["id"]] = line; f.write(json.dumps(line, ensure_ascii=False) + "\n")
            ft.write(json.dumps({"id": it["id"], "req": texts(it)[1], "trace": e.trace, "p_toolcall_step1": rescue_log.get(it["id"]), "p_ask": ask_log.get(it["id"])}, ensure_ascii=False) + "\n")
    print(f"done {len(items)} in {time.time()-t0:.0f}s")
    if items and "label" in items[0]:
        from scorer import score
        score(a.split, items, subs, verbose=True)


if __name__ == '__main__':
    main()
