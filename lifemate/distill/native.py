"""Teacher gọi tool bằng function calling gốc (tránh lỗi định dạng <tool_call> biến thể của teacher), kèm QUY ƯỚC THAM SỐ khai thác từ nhãn TRAIN.
Kết quả được ghi thành call/kết quả thực thi (RecEnv) -> chuyển sang định dạng <tool_call> của student khi build SFT."""
import json, re, sys, time, collections as C
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import load_split, load_catalog, tool_env
from prompt import build_messages, SYSTEM_RULES
from rollout import RecEnv

FMT_LINE = SYSTEM_RULES.split("\n")[2]   # dòng quy định định dạng <tool_call>
TEACHER_RULES = SYSTEM_RULES.replace(FMT_LINE,
    "- Chỉ gọi tool có trong danh sách, qua function calling (tên tool dùng '__' thay cho dấu chấm). Được gọi nhiều tool trong một lượt khi chúng độc lập; "
    "khi đã xong thì trả lời ngắn gọn bằng văn bản, không gọi tool.") + (
    "\n- Khi cần hỏi lại người dùng, BẮT BUỘC gọi sys__ask_missing_info (không hỏi bằng văn bản), sau khi đã làm xong các phần đủ thông tin."
    "\n- KHÔNG truyền tham số tuỳ chọn mà người dùng không nói rõ (nhãn/label, địa điểm khi là thành phố của người dùng, bộ lọc ngày khi không cần, ghi chú...)."
    "\n- Đọc dữ liệu tối thiểu: chỉ gọi tool đọc khi cần ID hoặc thông tin để quyết định.")

def conventions(split="train", ids_file=None, path=None):
    """Tỷ lệ mỗi tham số TUỲ CHỌN xuất hiện trong call gold (chỉ nhãn TRAIN)."""
    if path and Path(path).exists(): return json.load(open(path))
    cat, _ = load_catalog(split); items = load_split(split)
    if ids_file: keep = set(open(ids_file).read().split()); items = [x for x in items if x["id"] in keep]
    cnt = C.Counter(); use = C.Counter()
    for it in items:
        for c in it["label"]["tool_calls"]:
            t = cat.get(c["name"]);
            if not t: continue
            cnt[c["name"]] += 1
            for k in c["arguments"]: use[(c["name"], k)] += 1
    out = {}
    for n, t in cat.items():
        req = set(t["parameters"].get("required", [])); opt = [k for k in t["parameters"].get("properties", {}) if k not in req]
        if cnt[n] >= 4 and opt:
            out[n] = {"n": cnt[n], "rare": [k for k in opt if use[(n, k)] / cnt[n] < 0.15], "usual": [k for k in opt if use[(n, k)] / cnt[n] > 0.85]}
    if path: json.dump(out, open(path, "w"), ensure_ascii=False, indent=0)
    return out

def conv_text(item, conv):
    lines = []
    for a in item["context"]["installed_apps"].values():
        for n in a["tools"]:
            c = conv.get(n)
            if not c: continue
            s = []
            if c["rare"]: s.append("thường KHÔNG truyền " + ", ".join(c["rare"]))
            if c["usual"]: s.append("thường CÓ " + ", ".join(c["usual"]))
            if s: lines.append(f"- {n}: " + "; ".join(s))
    return ("\n\n# Quy ước tham số (theo dữ liệu mẫu)\n" + "\n".join(lines)) if lines else ""

def _compact(params):
    """Giữ kiểu/enum/required/x-ref; rút gọn mô tả tham số dài (tiết kiệm token, ~40% schema)."""
    P = json.loads(json.dumps(params))
    for k, v in P.get("properties", {}).items():
        d = v.get("description")
        if d and len(d) > 70: v["description"] = d[:70]
    return P

def fn_specs(item, cat, compact=True):
    fs = []
    for a in item["context"]["installed_apps"].values():
        for n in a["tools"] + []:
            t = cat.get(n)
            if t: fs.append({"type": "function", "function": {"name": n.replace(".", "__"), "description": t.get("description", ""), "parameters": _compact(t["parameters"]) if compact else t["parameters"]}})
    t = cat.get("sys.ask_missing_info")
    if t: fs.append({"type": "function", "function": {"name": "sys__ask_missing_info", "description": t.get("description", ""), "parameters": t["parameters"]}})
    return fs

def solve_native(cl, item, cat, split, model, conv=None, max_tokens=3072, temperature=0.0, max_steps=10, synthetic_only=False):
    env = RecEnv(tool_env(split, item["id"]))
    ut = [h.get("audio_text", "") for h in item["history"] if h["role"] == "user"]
    msgs = build_messages(item, cat, ut, item["audio_text"])
    sysc = msgs[0]["content"].replace(SYSTEM_RULES, TEACHER_RULES).split("\n\n# Tools")[0]   # schema đã có trong function specs -> bỏ bản liệt kê trùng (tiết kiệm token)
    msgs[0] = {"role": "system", "content": sysc + (conv_text(item, conv) if conv else "")}
    tools = fn_specs(item, cat); seen = set(); usd = 0.0; usage = []; t0 = time.time(); trunc = False; done = False; steps = 0; texts = []
    while not done and steps < max_steps:
        steps += 1
        r = cl.chat(msgs, model=model, max_tokens=max_tokens, temperature=temperature, synthetic_only=synthetic_only, tools=tools)
        usd += r["usd"]; usage.append(r["usage"]); texts.append(r["text"])
        if r.get("finish") == "length": trunc = True; break
        tcs = r["tool_calls"]
        if not tcs: break
        msgs.append({"role": "assistant", "content": r["text"] or "", "tool_calls": tcs})
        for tc in tcs:
            name = tc["function"]["name"].replace("__", "."); 
            try: args = json.loads(tc["function"].get("arguments") or "{}")
            except Exception: args = None
            if args is None: res = {"ok": False, "error": "arguments không phải JSON hợp lệ"}
            else:
                v = env.validate(name, args)
                key = json.dumps({"n": name, "a": args}, sort_keys=True, ensure_ascii=False)
                if not v.get("ok"): res = {"ok": False, "error": v.get("error", "lỗi schema") + " (call KHÔNG được thực hiện, hãy sửa)"}
                elif key in seen: res = {"ok": False, "error": "call này đã thực hiện rồi"}
                else:
                    seen.add(key); res = env.call(name, args)
                    if name == "sys.ask_missing_info": done = True
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res, ensure_ascii=False)})
            if done: break
    return {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash(), "exec_calls": env.calls, "exec_results": env.results,
            "trace": texts, "usd": usd, "turns": len(usage), "truncated": trunc, "sec": round(time.time() - t0, 1), "usage": usage, "model": model}
