"""Sinh dữ liệu train tổng hợp (split 'syn') bằng LLM qua API + kiểm chứng bằng zaic_tools.
Chế độ variants: với mỗi mẫu train (KHÔNG dùng dev/test), sinh N yêu cầu mới trên cùng trạng thái app.
Trạng thái lấy qua env.get_state() (API của zaic_tools), không đọc file state.json."""
import json, os, re, shutil, random, argparse, threading, time, copy, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import common
from common import load_split, load_catalog, tool_env
from prompt import build_messages, fmt_call, fmt_result, render_calendar
from llm_api import chat

SYS = """Bạn là chuyên gia xây dựng bộ dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt (agent gọi tool). Bạn viết dữ liệu cực kỳ chính xác, nhất quán với quy ước của bộ dữ liệu gốc."""

TASK = """Dưới đây là MỘT mẫu dữ liệu gốc: ngữ cảnh agent nhìn thấy (danh sách tool, bối cảnh, lịch sử hội thoại), TRẠNG THÁI ĐẦY ĐỦ của các app (agent không nhìn thấy, chỉ bạn thấy để tính đáp án), và yêu cầu cuối + chuỗi tool call ĐÚNG của mẫu gốc (để bạn học quy ước).

Nhiệm vụ: viết {n} yêu cầu MỚI của người dùng (thay cho yêu cầu cuối, GIỮ NGUYÊN lịch sử và trạng thái), mỗi yêu cầu kèm chuỗi tool call ĐÚNG TUYỆT ĐỐI.

Yêu cầu đa dạng:
{plan}
- Văn phong: lời nói tự nhiên như bản ghi giọng nói (có thể có "ờ", "à", "nha", "nhé", "giùm", phương ngữ Bắc/Trung/Nam như "mô, ni, rứa, hỉ, nghen, nớ"), đôi khi tự sửa lời ("à không, ..."). Số có thể viết bằng chữ ("sáu giờ rưỡi", "năm trăm nghìn") hoặc chữ số. Tên riêng/địa danh phải khớp dữ liệu trong trạng thái khi người dùng nhắc tới.
- Có thể dựa vào lịch sử hội thoại ("cái đó", "người đó", "hôm ấy") khi hợp lý.

QUY ƯỚC BẮT BUỘC cho chuỗi tool call (giống mẫu gốc):
1. Chỉ dùng tool có trong danh sách; tên tham số đúng schema; không thêm tham số tuỳ chọn không cần thiết.
2. ID (device_id, contact_id, chat_id, event_id, bill_id, ...) phải tồn tại trong trạng thái VÀ agent phải gọi tool đọc tương ứng để lấy ID đó trước (trừ khi ID đã xuất hiện trong kết quả tool ở lịch sử). Bắt chước cách mẫu gốc gọi tool đọc (gọi tool nào, có/không có tham số lọc).
3. contacts.search: query là tên/quan hệ đúng như người dùng nói, viết hoa theo danh bạ (vd "Minh", "Sếp Dũng", "Mẹ"). Nếu kết quả tìm ra NHIỀU người phù hợp mà không phân biệt được -> gọi sys.ask_missing_info(tool_name=tool cần ID, params=[tên tham số ID]) rồi DỪNG.
4. Thiếu thông tin bắt buộc không suy ra được (số tiền, giờ, người nhận...) -> các bước làm được vẫn làm, rồi sys.ask_missing_info với đúng tên tool và tên tham số thiếu, và DỪNG (ask luôn là call cuối).
5. Yêu cầu ngoài khả năng các app đã cài, người dùng huỷ/đổi ý giữa chừng, hoặc chỉ trò chuyện/cảm ơn -> tool_calls = [].
6. Yêu cầu có điều kiện ("nếu mai mưa thì...", "ví đủ thì..."): gọi tool đọc để kiểm tra trước, rồi chỉ thực hiện nhánh đúng theo dữ liệu trạng thái.
7. Thời điểm: ISO-8601 đủ giây và +07:00 (vd 2026-11-11T05:30:00+07:00), tính từ current_time; ngày dạng YYYY-MM-DD; tiền là số nguyên VND; số điện thoại giữ nguyên chuỗi.
8. Trường văn bản tự do (content, title, body, note, label, subject...) ngắn gọn, dùng lại lời người dùng.
9. Không làm lại thao tác đã làm trong lịch sử. Không gọi tool thừa.
10. Thao tác ghi phải thực sự có tác dụng trên trạng thái (đúng ID, đủ số dư...).

Trả về DUY NHẤT JSON: {{"samples": [{{"request": "...", "tool_calls": [{{"name": "...", "arguments": {{...}}}}], "why": "giải thích ngắn"}}]}}

===== NGỮ CẢNH AGENT =====
{ctx}

===== TRẠNG THÁI APP (chỉ bạn thấy) =====
{state}

===== YÊU CẦU CUỐI GỐC & ĐÁP ÁN =====
Yêu cầu: {req}
Tool calls đúng: {gold}
"""

PLANS = [
 "- Yêu cầu 1: cùng loại việc với mẫu gốc nhưng đổi đối tượng/tham số (người khác, thiết bị khác, giờ khác, số tiền khác).",
 "- Yêu cầu 2: việc nhiều bước dùng 2-3 app KHÁC trong danh sách đã cài (không chỉ app của mẫu gốc).",
 "- Yêu cầu 3: yêu cầu có điều kiện hoặc cần suy luận từ dữ liệu (so sánh, chọn cái sớm nhất/rẻ nhất, tính giờ).",
 "- Yêu cầu 4: chọn MỘT trong: thiếu thông tin bắt buộc (phải sys.ask_missing_info), tìm liên hệ bị trùng tên (ask), yêu cầu ngoài phạm vi các app (tool_calls rỗng), hoặc người dùng tự huỷ yêu cầu giữa câu (rỗng).",
]

ROOT = common.ROOT
SPLIT = "syn"
SYN = ROOT / "syn"
def set_split(name):
    global SPLIT, SYN
    SPLIT = name; SYN = ROOT / name
lock = threading.Lock()

def setup_syn():
    (SYN / "syn_environment").mkdir(parents=True, exist_ok=True)
    if not (SYN / "zaic_tools").exists():
        shutil.copytree(ROOT / "train" / "zaic_tools", SYN / "zaic_tools")
    shutil.copy(ROOT / "train" / "train_tools_catalog.json", SYN / "syn_tools_catalog.json")

def make_prompt(it, cat, state):
    ut = [h.get("audio_text", "") for h in it["history"] if h["role"] == "user"]
    msgs = build_messages(it, cat, ut, "<YÊU CẦU CUỐI>")
    ctx = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs[:-1])
    rnd = random.Random(hash(it["id"]) & 0xffff)
    plans = PLANS[:3] + ([PLANS[3]] if rnd.random() < 0.6 else ["- Yêu cầu 4: một việc thường ngày khác hoàn toàn với mẫu gốc, dùng app đã cài."])
    plans = [p.replace("Yêu cầu %d" % (k + 1), "Yêu cầu %d" % (k + 1)) for k, p in enumerate(plans)]
    return TASK.format(n=len(plans), plan="\n".join(plans), ctx=ctx, state=json.dumps(state, ensure_ascii=False),
                       req=it["audio_text"], gold=json.dumps(it["label"]["tool_calls"], ensure_ascii=False))

def parse_json(t):
    i = t.find("{")
    if i < 0: return None
    try: return json.JSONDecoder(strict=False).raw_decode(t[i:])[0]
    except Exception:
        m = re.search(r"\{.*\}", t, re.S)
        try: return json.loads(m.group(0), strict=False) if m else None
        except Exception: return None

def verify_and_build(it, state0, s, new_id):
    """Chạy chuỗi call trên trạng thái gốc; trả về (record, lý do lỗi)."""
    calls = s.get("tool_calls") or []
    if not isinstance(calls, list): return None, "calls not list"
    meta = {"question_id": new_id, "current_time": it["context"]["current_time"],
            "tools": [t for a in it["context"]["installed_apps"].values() for t in a["tools"]]}
    entry = {"_meta": meta, **copy.deepcopy(state0)}
    d = SYN / f"{SPLIT}_environment" / new_id; d.mkdir(parents=True, exist_ok=True)
    json.dump(entry, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False)
    env = tool_env(SPLIT, new_id)
    results = []
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or "name" not in c: return None, "bad call"
        if c["name"] == "sys.ask_missing_info" and i != len(calls) - 1: return None, "ask not last"
        r = env.call(c["name"], c.get("arguments") or {})
        if not r.get("ok"): return None, f"schema: {r.get('error')}"
        if r.get("done") is False: return None, f"noop: {r.get('message')}"
        results.append(r)
    rec = copy.deepcopy(it)
    rec["id"] = new_id; rec["audio"] = None; rec["audio_text"] = s["request"]; rec["src"] = it["id"]
    rec["label"] = {"tool_calls": [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in calls], "tool_results": results, "final_state": {}}
    return rec, None

SOLVE = """Bạn là agent trợ lý giọng nói chuẩn mực. Cho ngữ cảnh agent, TRẠNG THÁI app (để bạn biết kết quả các tool đọc sẽ trả về), và một danh sách yêu cầu ĐỘC LẬP của người dùng (mỗi yêu cầu thay cho lượt cuối, cùng lịch sử).
Với MỖI yêu cầu, viết chuỗi tool call đúng theo các quy ước sau:
{rules}

Trả về DUY NHẤT JSON: {{"answers": [{{"i": số thứ tự, "tool_calls": [...]}}]}}

===== NGỮ CẢNH AGENT =====
{ctx}

===== TRẠNG THÁI APP =====
{state}

===== CÁC YÊU CẦU =====
{reqs}
"""
RULES = TASK.split("QUY ƯỚC BẮT BUỘC cho chuỗi tool call (giống mẫu gốc):")[1].split("Trả về DUY NHẤT JSON")[0].strip()

def _norm_v(v):
    if isinstance(v, str): return " ".join(v.lower().split())
    return v

def write_sig(calls, cat, fz):
    """Chữ ký các call ghi/ask (bỏ trường fuzzy) để so khớp giữa generator và solver."""
    out = []
    if calls is not None and not isinstance(calls, list): return ["__bad__"]
    for c in calls or []:
        if not isinstance(c, dict) or not isinstance(c.get("arguments", {}), dict): return ["__bad__"]
        n = c.get("name", ""); k = cat.get(n, {}).get("kind", "write")
        if k == "read": continue
        args = {a: _norm_v(v) for a, v in (c.get("arguments") or {}).items() if a not in fz.get(n, set())}
        if n == "sys.ask_missing_info": args = {"tool_name": args.get("tool_name"), "params": sorted(args.get("params") or [])}
        out.append(json.dumps([n, args], sort_keys=True, ensure_ascii=False))
    return sorted(out)

def provenance_ok(it, rec, cat):
    """Mọi giá trị tham số ID (x-ref hoặc tên *_id) phải xuất hiện trong kết quả tool trước đó hoặc lịch sử."""
    seen = json.dumps([h.get("tool_results") for h in it["history"]], ensure_ascii=False)
    for c, r in zip(rec["label"]["tool_calls"], rec["label"]["tool_results"] + [None]):
        props = cat.get(c["name"], {}).get("parameters", {}).get("properties", {})
        for a, v in (c.get("arguments") or {}).items():
            if (props.get(a, {}).get("x-ref") or a.endswith("_id")) and c["name"] != "sys.ask_missing_info":
                vals = v if isinstance(v, list) else [v]
                for x in vals:
                    if isinstance(x, str) and json.dumps(x, ensure_ascii=False) not in seen:
                        return False, f"id {a}={x} chưa được tra"
        seen += json.dumps(r, ensure_ascii=False) if r is not None else ""
    return True, None

def work(it, cat, model, effort, fz=None, state0=None, prompt=None, id_prefix="syn_"):
    if state0 is None:
        env = tool_env("train", it["id"]); state0 = env.get_state()
    p = prompt or make_prompt(it, cat, state0)
    t, usage = chat(SYS, p, model=model, effort=effort)
    o = parse_json(t)
    cands = [x for x in ((o or {}).get("samples", []) if isinstance(o, dict) else []) if isinstance(x, dict) and x.get("request")]
    out, errs = [], []
    if not cands: return out, ["no samples"], usage
    ut = [h.get("audio_text", "") for h in it["history"] if h["role"] == "user"]
    msgs = build_messages(it, cat, ut, "<YÊU CẦU CUỐI>")
    ctx = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs[:-1])
    sp = SOLVE.format(rules=RULES, ctx=ctx, state=json.dumps(state0, ensure_ascii=False), reqs="\n".join(f"{i}. {x['request']}" for i, x in enumerate(cands)))
    t2, u2 = chat(SYS, sp, model=model, effort=effort)
    usage = {k: usage.get(k, 0) + u2.get(k, 0) for k in ("input_tokens", "output_tokens")}
    o2 = parse_json(t2); sol = {a.get("i"): a.get("tool_calls") for a in ((o2 or {}).get("answers", []) if isinstance(o2, dict) else []) if isinstance(a, dict)}
    for j, x in enumerate(cands):
        if write_sig(x.get("tool_calls"), cat, fz) != write_sig(sol.get(j), cat, fz):
            errs.append("disagree"); continue
        rec, err = verify_and_build(it, state0, x, f"{id_prefix}{it['id']}_{j}")
        if not rec: errs.append(err); continue
        ok, err = provenance_ok(it, rec, cat)
        if not ok: errs.append("prov: " + err); continue
        rec["why"] = x.get("why"); out.append(rec)
    return out, errs, usage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--model", default="gpt-5.5"); ap.add_argument("--effort", default="medium"); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_syn()
    cat, _ = load_catalog("train")
    from scorer import fuzzy_map
    fz = fuzzy_map(cat)
    keep = open(a.ids).read().split()
    items = {x["id"]: x for x in load_split("train")}
    todo = [items[i] for i in keep if i in items][a.start:]
    if a.n: todo = todo[:a.n]
    outp = Path(a.out or (SYN / "syn.jsonl"))
    done = set()
    if outp.exists():
        for l in open(outp, encoding="utf-8"):
            done.add(json.loads(l)["src"])
    todo = [x for x in todo if x["id"] not in done]
    print(f"todo {len(todo)} (đã có {len(done)})", flush=True)
    stats = {"ok": 0, "bad": 0, "fail": 0, "in": 0, "out": 0}; errc = {}
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex, open(outp, "a", encoding="utf-8") as f:
        futs = {ex.submit(work, it, cat, a.model, a.effort, fz): it for it in todo}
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
            if k % 10 == 0:
                print(f"{k+1}/{len(todo)} {stats} errs={errc} {time.time()-t0:.0f}s", flush=True)
    print("XONG", stats, errc, flush=True)

if __name__ == "__main__":
    main()
