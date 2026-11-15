"""Teacher LLM làm agent trên mẫu TRAIN (chỉ VĂN BẢN transcript chuẩn, không audio), đúng prompt/định dạng <tool_call> của student,
một ToolEnv/mẫu, tool result thật từ zaic_tools. Dùng để (1) hiệu chuẩn teacher so với nhãn gold, (2) sinh quỹ đạo cho dữ liệu mới.
python distill/rollout.py --ids ../splits_train.txt --n 100 --seed 0 --out ../research/distill/calib_spark13.jsonl --model muse-spark-1.3 --workers 12"""
import argparse, json, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import load_split, load_catalog, tool_env
from agent_batch import Episode
from meta_client import MetaClient, Ledger, BudgetError

class RecEnv:
    """Bọc ToolEnv để ghi lại (call, result) của các call THỰC SỰ được thực thi (dùng làm nhãn SFT)."""
    def __init__(self, env): self.env, self.calls, self.results = env, [], []
    def validate(self, n, a): return self.env.validate(n, a)
    def call(self, n, a):
        r = self.env.call(n, a); self.calls.append({"name": n, "arguments": a}); self.results.append(r); return r
    def get_tool_calls(self): return self.env.get_tool_calls()
    def get_state_hash(self): return self.env.get_state_hash()

def solve(cl, item, cat, split, model, max_tokens=1024, temperature=0.0, max_steps=10, synthetic_only=False, user_texts=None, request_text=None):
    """Một lần giải: một ToolEnv mới cho mẫu, prompt student (văn bản sạch), teacher sinh <tool_call>, kết quả tool thật."""
    env = RecEnv(tool_env(split, item["id"]))
    ut = user_texts if user_texts is not None else [h.get("audio_text", "") for h in item["history"] if h["role"] == "user"]
    ep = Episode(item, env, cat, ut, request_text if request_text is not None else item["audio_text"], max_steps=max_steps)
    usd = 0.0; usage = []; t0 = time.time(); trunc = False
    while not ep.done:
        r = cl.chat(ep.msgs, model=model, max_tokens=max_tokens, temperature=temperature, synthetic_only=synthetic_only)
        usd += r["usd"]; usage.append(r["usage"]); ep.feed(r["text"])
        if r.get("finish") == "length": trunc = True; ep.done = True
    return {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash(), "exec_calls": env.calls, "exec_results": env.results,
            "trace": ep.trace, "usd": usd, "turns": len(usage), "truncated": trunc, "sec": round(time.time() - t0, 1), "usage": usage, "model": model}

NATIVE = {"on": False, "conv": None}
def run_one(cl, item, cat, split, model, max_tokens, temperature, max_steps):
    if NATIVE["on"]:
        from native import solve_native
        return solve_native(cl, item, cat, split, model, conv=NATIVE["conv"], max_tokens=max_tokens, temperature=temperature, max_steps=max_steps)
    return solve(cl, item, cat, split, model, max_tokens, temperature, max_steps)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--split", default="train"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="muse-spark-1.3"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_tokens", type=int, default=1024); ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--max_steps", type=int, default=10)
    ap.add_argument("--ledger", default="../research/distill/meta_ledger.json"); ap.add_argument("--cap", type=float, default=50.0); ap.add_argument("--phase_cap", type=float, default=3.0)
    ap.add_argument("--native", action="store_true"); ap.add_argument("--conv", default="../research/distill/conventions_train.json")
    a = ap.parse_args()
    if a.native:
        from native import conventions
        NATIVE["on"] = True; NATIVE["conv"] = conventions("train", "../splits_train.txt", a.conv)
    cat, _ = load_catalog(a.split); tr = {x["id"]: x for x in load_split(a.split)}
    ids = [i for i in open(a.ids).read().split() if i in tr]
    if a.n: random.Random(a.seed).shuffle(ids); ids = ids[:a.n]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    ids = [i for i in ids if i not in done]
    led = Ledger(a.ledger, a.cap); start = led.spent(); cl = MetaClient(led); lock = threading.Lock(); stop = threading.Event()
    print(f"[rollout] {len(ids)} mẫu (đã có {len(done)}), model {a.model}, trần pha ${a.phase_cap} (đã chi tổng {start:.4f})", flush=True)
    def job(i):
        if stop.is_set(): return None
        if led.spent() - start > a.phase_cap: stop.set(); return None
        try: return run_one(cl, tr[i], cat, a.split, a.model, a.max_tokens, a.temperature, a.max_steps)
        except BudgetError as e: stop.set(); print("[rollout] BUDGET", e, flush=True); return None
        except Exception as e: print("[rollout] lỗi", i, type(e).__name__, str(e)[:200], flush=True); return None
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as f:
        for fu in as_completed([ex.submit(job, i) for i in ids]):
            r = fu.result()
            if r:
                with lock: f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); n += 1
                if n % 10 == 0: print(f"[rollout] {n} xong, chi pha ${led.spent()-start:.4f}", flush=True)
    print(f"[rollout] XONG {n} mẫu; chi pha ${led.spent()-start:.4f}; tổng ${led.spent():.4f}", flush=True)

if __name__ == "__main__":
    main()
