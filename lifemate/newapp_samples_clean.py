"""[bản sạch 10/11: loại app trùng tên public] Sinh hội thoại dùng APP MỚI (split syn2): nền là mẫu train (bối cảnh, lịch sử, app cũ) + 1-3 app mới."""
import json, random, argparse, time, copy, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import common
from common import load_split, load_catalog, tool_env
import syn_gen
from syn_gen import TASK, SYS, work
from prompt import build_messages
import os
if os.environ.get("LOCAL_LLM") == "1":   # 10/11: teacher tự host Qwen3.6-27B-FP8 (Apache-2.0) thay API
    import llm_local; syn_gen.chat = llm_local.chat

PLANS_NEW = [
 "- Yêu cầu 1: dùng app MỚI {a1} cho một việc đơn giản (có thể cần tra cứu trước để lấy ID).",
 "- Yêu cầu 2: việc nhiều bước kết hợp app MỚI {a2} với một app khác đã cài (ví dụ nhắn tin, lịch, nhắc việc, ví).",
 "- Yêu cầu 3: yêu cầu có điều kiện/so sánh/chọn lựa dựa trên dữ liệu của app MỚI {a3} (rẻ nhất, sớm nhất, còn chỗ không...).",
 "- Yêu cầu 4: chọn MỘT trong: thiếu thông tin bắt buộc khi dùng app MỚI (phải sys.ask_missing_info), dữ liệu mơ hồ trùng tên (ask), yêu cầu ngoài phạm vi mọi app đã cài (rỗng), hoặc người dùng tự huỷ giữa câu (rỗng).",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--reps", type=int, default=1); ap.add_argument("--rep_start", type=int, default=0)
    ap.add_argument("--model", default="gpt-5.5"); ap.add_argument("--effort", default="medium"); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    syn_gen.set_split("syn2")
    S2 = common.ROOT / "syn2"
    cat, _ = load_catalog("syn2")
    new_specs = [json.load(open(p, encoding="utf-8")) for p in sorted((S2 / "apps_new").glob("*.json"))]
    # 10/11 (FAQ BTC 09/11): loại mọi app syn2 trùng TÊN app chỉ có ở public để tránh mọi nghi ngờ
    PO = {"ecommerce","event_tickets","grocery","habit_tracker","pantry","parking","public_transit","recipes","stocks","train_bus_tickets","translator"}
    cat_ids = {x["id"] for x in json.load(open(S2 / "syn2_tools_catalog.json", encoding="utf-8"))["apps"]}
    new_specs = [sp for sp in new_specs if sp["catalog"]["id"] not in PO and sp["catalog"]["id"] in cat_ids]
    if os.environ.get("W3_ONLY"):   # E131 (13/11): chỉ dùng app đợt 3
        _w3 = set(json.load(open(os.environ["W3_ONLY"]))); new_specs = [sp for sp in new_specs if sp["catalog"]["id"] in _w3]
    print("new apps:", len(new_specs), flush=True)
    from scorer import fuzzy_map
    fz = fuzzy_map(cat)
    keep = open(a.ids).read().split()
    base = [x for x in load_split("train") if x["id"] in set(keep)]
    if a.n: base = base[:a.n]
    jobs = []
    for rep in range(a.rep_start, a.rep_start + a.reps):
        for it in base:
            rnd = random.Random(f"{it['id']}-{rep}")
            k = rnd.choice([1, 1, 2, 2, 3])
            specs = rnd.sample(new_specs, k)
            it2 = copy.deepcopy(it); it2["id"] = f"{it['id']}r{rep}"
            # bỏ bớt app cũ để danh sách không quá dài; đôi khi bỏ lịch sử
            apps_old = list(it2["context"]["installed_apps"].items())
            rnd.shuffle(apps_old); apps_old = apps_old[:max(3, len(apps_old) - k * 2)]
            used_hist = {c["name"].split(".")[0] for h in it2["history"] for c in (h.get("tool_calls") or [])}
            if rnd.random() < 0.35 or not used_hist <= {a_ for a_, _ in apps_old}:
                if rnd.random() < 0.5: it2["history"] = []
            inst = dict(apps_old)
            for sp in specs: inst[sp["catalog"]["id"]] = {"tools": [t["name"] for t in sp["catalog"]["tools"]]}
            items = list(inst.items()); rnd.shuffle(items)
            it2["context"]["installed_apps"] = dict(items)
            # history calls must reference installed apps; nếu không, bỏ lịch sử
            if any(c["name"].split(".")[0] not in inst for h in it2["history"] for c in (h.get("tool_calls") or [])): it2["history"] = []
            st = tool_env("train", it["id"]).get_state()
            st = {k_: v for k_, v in st.items() if k_ in inst}
            for sp in specs: st[sp["catalog"]["id"]] = copy.deepcopy(rnd.choice(sp["states"]))
            names = [sp["catalog"]["id"] for sp in specs]
            plans = [PLANS_NEW[0].format(a1=names[0]), PLANS_NEW[1].format(a2=names[-1]), PLANS_NEW[2].format(a3=rnd.choice(names)), PLANS_NEW[3]]
            ut = [h.get("audio_text", "") for h in it2["history"] if h["role"] == "user"]
            msgs = build_messages(it2, cat, ut, "<YÊU CẦU CUỐI>")
            ctx = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs[:-1])
            prompt = TASK.format(n=4, plan="\n".join(plans), ctx=ctx, state=json.dumps(st, ensure_ascii=False),
                                 req=it["audio_text"] + "  (mẫu gốc dùng app cũ, chỉ để tham khảo quy ước)", gold=json.dumps(it["label"]["tool_calls"], ensure_ascii=False))
            jobs.append((it2, st, prompt))
    outp = Path(a.out); done = set()
    if outp.exists():
        for l in open(outp, encoding="utf-8"): done.add(json.loads(l)["src"])
    jobs = [j for j in jobs if j[0]["id"] not in done]
    print("jobs", len(jobs), flush=True)
    stats = {"ok": 0, "bad": 0, "fail": 0, "in": 0, "out": 0}; errc = {}; t0 = time.time(); lock = threading.Lock()
    with ThreadPoolExecutor(a.threads) as ex, open(outp, "a", encoding="utf-8") as f:
        futs = {ex.submit(work, it2, cat, a.model, a.effort, fz, st, prompt, "syn2_"): it2 for it2, st, prompt in jobs}
        for k, fu in enumerate(as_completed(futs)):
            try:
                recs, errs, usage = fu.result()
                with lock:
                    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                stats["ok"] += len(recs); stats["bad"] += len(errs)
                stats["in"] += usage.get("input_tokens", 0); stats["out"] += usage.get("output_tokens", 0)
                for e in errs: errc[e.split(":")[0]] = errc.get(e.split(":")[0], 0) + 1
            except Exception as e:
                stats["fail"] += 1; print("FAIL", futs[fu]["id"], str(e)[:200], flush=True)
            if k % 10 == 0: print(f"{k+1}/{len(jobs)} {stats} errs={errc} {time.time()-t0:.0f}s", flush=True)
    print("XONG", stats, errc, flush=True)

if __name__ == "__main__":
    main()
