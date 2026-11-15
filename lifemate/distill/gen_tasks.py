"""Sinh tình huống mới kiểu APIGen-MT, CHỈ dữ liệu văn bản (theo BTC):
 1) Lấy trạng thái thật của một mẫu nguồn qua ToolEnv (split train hoặc split tổng hợp syn*): gọi các tool ĐỌC không cần tham số -> bản tóm tắt.
 2) Teacher viết K yêu cầu nói tiếng Việt mới, đa dạng loại (một/nhiều hành động, có điều kiện, hỏi lại, ngoài phạm vi, tham chiếu lịch sử).
 3) Mỗi yêu cầu được teacher GIẢI HAI LẦN độc lập (T=0 và T=0.7) trong ToolEnv mới; chỉ giữ khi cùng state_hash, cùng tập call GHI
    (và đúng hành vi cho loại hỏi lại / ngoài phạm vi), không bị cắt cụt.
 4) Xuất item dạng mẫu train (label.tool_calls/tool_results = call thực thi của lần giải T=0) để build_extra_dual.py chuyển sang SFT.
Nội dung có trạng thái TRAIN -> chỉ model Standard. Contributor (rẻ) chỉ khi --synthetic_only (split syn*: trạng thái tự sinh).
python distill/gen_tasks.py --split train --ids ../splits_fit.txt --n_src 40 --k 4 --out ../research/distill/gen_train_v1.jsonl --phase_cap 5"""
import argparse, json, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from common import load_split, load_catalog, tool_env
from prompt import render_tools, render_context
from meta_client import MetaClient, Ledger, BudgetError
from rollout import solve, RecEnv
from native import solve_native, conventions
from canon import canon_calls, drop_empty_retries

CONV = {}
TYPES = ["single", "multi", "multi", "conditional", "conditional", "ask", "oos", "history"]

def digest(item, cat, split, max_chars=6000, per_tool=1400):
    env = tool_env(split, item["id"]); parts = []
    for app, a in item["context"]["installed_apps"].items():
        for n in a["tools"]:
            t = cat.get(n)
            if not t or t.get("kind") != "read" or t["parameters"].get("required"): continue
            try: r = env.call(n, {})
            except Exception as e: continue
            s = json.dumps(r, ensure_ascii=False)
            parts.append(f"{n}() -> {s[:per_tool]}")
    out = "\n".join(parts)
    return out[:max_chars]

GEN_SYS = ("Bạn thiết kế dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt LifeMate (gọi tool của các app đã cài trên điện thoại). "
           "Bạn viết lời người dùng NÓI thật, tự nhiên, không viết lời giải.")

HIST_READ_EXEC = ("  history: có 1–2 lượt trước trong đó người dùng CHỈ HỎI/XEM dữ liệu đang có (không tạo/sửa/xoá/đặt/gửi gì); trợ lý trả lời đúng theo dữ liệu thật ở trên; "
                  "lượt cuối tham chiếu đối tượng đã được nhắc ở lượt trước ('cái đó', 'người vừa rồi', 'dời cái đó sang…').\n")
HIST_LEGACY = "  history: có 1–2 lượt trước (người dùng nói gì, trợ lý đã làm xong và trả lời ngắn), lượt cuối tham chiếu lượt trước ('cái đó', 'người vừa rồi', 'dời sang…').\n"
HISTORY_MODE = {"mode": "legacy"}

def gen_prompt(item, cat, dig, k, types):
    return (f"# Bối cảnh\n{render_context(item)}\n\n# Tool của các app đã cài\n{render_tools(item, cat)}\n\n# Dữ liệu hiện có trong app (kết quả các tool đọc)\n{dig}\n\n"
            f"# Yêu cầu\nViết {k} yêu cầu MỚI của người dùng, mỗi yêu cầu thuộc đúng loại sau theo thứ tự: {', '.join(types)}.\n"
            "- single: một hành động; multi: 2–3 hành động liên quan hoặc độc lập trong một câu; conditional: 'nếu/mà … thì …, không thì …' phụ thuộc kết quả đọc (giá, số dư, thời tiết, lịch, trạng thái thiết bị…);\n"
            "  ask: thiếu một thông tin BẮT BUỘC không thể suy ra (người nhận mơ hồ, không nói số tiền/giờ…); oos: việc mà không app nào đã cài làm được, hoặc người dùng tự huỷ/đổi ý, hoặc chỉ trò chuyện;\n"
            + (HIST_READ_EXEC if HISTORY_MODE["mode"] == "read_exec" else HIST_LEGACY) +
            "- Dùng đúng tên người, địa điểm, sản phẩm, thiết bị, số liệu CÓ TRONG dữ liệu trên (trừ loại ask/oos khi cần). Thời gian tương đối theo current_time.\n"
            "- Văn nói tiếng Việt đa dạng vùng miền (Bắc/Trung/Nam), có thể có từ đệm, tự sửa ('à không', 'nhầm'), số đọc bằng chữ hoặc chữ số, đôi khi chen từ tiếng Anh thông dụng. Không dùng ngoặc, không gạch đầu dòng trong lời nói.\n"
            "- Ưu tiên thực thể có trong dữ liệu; tối đa 1 yêu cầu nhắc tới thứ không thấy trong dữ liệu (để luyện trường hợp tìm không ra).\n"
            "- Không lặp lại cùng một kiểu câu; mỗi yêu cầu 8–40 từ.\n"
            'Chỉ trả về JSON: {"requests": [{"type": "...", "history": [{"user": "...", "assistant": "..."}], "request": "..."}]} (history rỗng nếu không có).')

CLAIM_WRITE = re.compile(r"\bđã\s+(tạo|đặt|bật|tắt|gửi|chuyển|thêm|xoá|xóa|dời|đổi|huỷ|hủy|lưu|hẹn|mua|thanh toán|nạp|bắt đầu|kết thúc|cập nhật|ghi|chia sẻ|mở|khoá|khóa)\b", re.I)

def exec_history(cl, it, hist, cat, split, model, synthetic_only):
    """read_exec: chạy từng lượt user của history bằng teacher trên ToolEnv gốc (môi trường không đổi vì chỉ nhận call ĐỌC).
    Lượt trợ lý được thay bằng tool_calls/tool_results thật + câu trả lời teacher. Trả (hist mới | None, lý do, chi phí)."""
    out, usd = [], 0.0
    for k in range(0, len(hist), 2):
        u, a_txt = hist[k], hist[k + 1].get("text") or ""
        if CLAIM_WRITE.search(a_txt): return None, "history khẳng định đã ghi", usd
        syn = dict(it); syn["history"] = list(out); syn["audio_text"] = u["audio_text"]
        r = solve_native(cl, syn, cat, split, model, conv=CONV, temperature=0.0, synthetic_only=synthetic_only); usd += r["usd"]
        if r["truncated"]: return None, "history cắt cụt", usd
        if any(cat.get(c["name"], {}).get("kind") == "write" or c["name"].startswith("sys.") for c in r["exec_calls"]): return None, "history có call ghi/ask", usd
        txt = next((t for t in reversed(r["trace"]) if t), "") or a_txt
        if CLAIM_WRITE.search(txt): return None, "history (teacher) khẳng định đã ghi", usd
        out += [u, {"role": "assistant", "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in r["exec_calls"]],
                    "tool_results": r["exec_results"], "text": txt}]
    return out, "ok", usd

def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: return None
    try: return json.loads(m.group(0), strict=False)   # strict=False: chấp nhận xuống dòng/tab thô trong chuỗi
    except Exception: return None

def writes(r, cat):
    return sorted(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in r["exec_calls"] if cat.get(c["name"], {}).get("kind") == "write")

def agree(a, b, typ, cat):
    if a["truncated"] or b["truncated"]: return False, "cắt cụt"
    if a["state_hash"] != b["state_hash"]: return False, "khác state"
    if writes(a, cat) != writes(b, cat): return False, "khác call ghi"
    ask = lambda r: [c for c in r["exec_calls"] if c["name"] == "sys.ask_missing_info"]
    if typ == "ask" and not (ask(a) and ask(b) and ask(a)[-1]["arguments"].get("tool_name") == ask(b)[-1]["arguments"].get("tool_name")): return False, "ask không nhất quán"
    if typ == "oos" and (writes(a, cat) or ask(a)): return False, "oos có ghi/ask"
    if typ != "ask" and ask(a) != ask(b): return False, "ask lệch"
    return True, "ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train"); ap.add_argument("--ids", required=True); ap.add_argument("--n_src", type=int, default=40); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True); ap.add_argument("--model", default="deepseek-v4-pro"); ap.add_argument("--synthetic_only", action="store_true")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--ledger", default="../research/distill/shop_ledger.json"); ap.add_argument("--cap", type=float, default=92.0); ap.add_argument("--phase_cap", type=float, default=5.0)
    ap.add_argument("--conv", default="../research/distill/conventions_train.json")
    ap.add_argument("--types", default="", help="giới hạn loại yêu cầu, vd multi,conditional,history (rỗng = phân bố TYPES gốc)")
    ap.add_argument("--history_mode", choices=["legacy", "read_exec"], default="legacy",
                    help="legacy = lịch sử là câu chữ teacher viết (dữ liệu E33 đông cứng); read_exec (05/11) = lượt trước được CHẠY thật bằng teacher, chỉ nhận call đọc, ghi kèm tool_calls/tool_results thật; loại nếu lượt trước có call ghi hoặc lời trợ lý khẳng định đã ghi")
    a = ap.parse_args(); HISTORY_MODE["mode"] = a.history_mode
    global CONV; CONV = conventions("train", "../splits_train.txt", a.conv)
    if a.model.endswith("-contributor") and not (a.synthetic_only and a.split != "train"): raise SystemExit("contributor chỉ cho split tổng hợp + --synthetic_only")
    cat, _ = load_catalog(a.split); items = {x["id"]: x for x in load_split(a.split)}
    ids = [i for i in open(a.ids).read().split() if i in items]; rnd = random.Random(a.seed); rnd.shuffle(ids); ids = ids[:a.n_src]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); rej = out.with_suffix(".rejected.jsonl")
    done_src = {json.loads(l)["meta"]["source"] for l in open(out)} if out.exists() else set()
    if rej.exists(): done_src |= {json.loads(l)["source"] for l in open(rej)}
    ids = [i for i in ids if i not in done_src]
    led = Ledger(a.ledger, a.cap); start = led.spent(); cl = MetaClient(led); lock = threading.Lock(); stop = threading.Event(); stats = {"ok": 0, "rej": 0}
    print(f"[gen] {len(ids)} nguồn × {a.k}, split {a.split}, model {a.model}, trần pha ${a.phase_cap}", flush=True)
    def job(sid):
        if stop.is_set() or led.spent() - start > a.phase_cap: stop.set(); return []
        it = items[sid]; pool_t = [t for t in a.types.split(",") if t] or TYPES; types = [rnd.choice(pool_t) for _ in range(a.k)]
        try:
            dig = digest(it, cat, a.split)
            msgs = [{"role": "system", "content": GEN_SYS}, {"role": "user", "content": gen_prompt(it, cat, dig, a.k, types)}]
            g = None; reqs = []; gen_usd = 0.0
            for _try in range(2):   # thử lại một lần nếu không parse được; max_tokens lớn vì token suy luận (~3.4k) tính vào completion
                g = cl.chat(msgs, model=a.model, max_tokens=6144, temperature=0.9, synthetic_only=a.synthetic_only); gen_usd += g["usd"]
                reqs = (parse_json(g["text"]) or {}).get("requests") or []
                if reqs: break
            g["usd"] = gen_usd
            if not reqs:
                return [("rej", {"source": sid, "why": f"gen rỗng finish={g['finish']} out_tok={g['usage'].get('completion_tokens')}", "head": g["text"][:300], "usd": gen_usd})]
        except BudgetError as e: stop.set(); print("[gen] BUDGET", e, flush=True); return []
        except Exception as e: return [("rej", {"source": sid, "why": f"gen lỗi {type(e).__name__}: {str(e)[:150]}"})]
        res = []
        for j, q in enumerate(reqs[:a.k]):
            req = (q.get("request") or "").strip(); typ = q.get("type") or (types[j] if j < len(types) else "single")
            if not req: continue
            hist = []
            for h in (q.get("history") or [])[:2]:
                if h.get("user") and h.get("assistant"): hist += [{"role": "user", "audio_text": h["user"]}, {"role": "assistant", "text": h["assistant"]}]
            if hist and HISTORY_MODE["mode"] == "read_exec":
                try: hist, why_h, usd_h = exec_history(cl, it, hist, cat, a.split, a.model, a.synthetic_only)
                except BudgetError as e: stop.set(); print("[gen] BUDGET", e, flush=True); break
                except Exception as e: hist, why_h, usd_h = None, f"history lỗi {type(e).__name__}", 0.0
                if hist is None: res.append(("rej", {"source": sid, "type": typ, "request": req, "why": why_h, "usd": usd_h})); continue
            syn = dict(it); syn["history"] = hist; syn["audio_text"] = req
            try:
                A = solve_native(cl, syn, cat, a.split, a.model, conv=CONV, temperature=0.0, synthetic_only=a.synthetic_only)
                B = solve_native(cl, syn, cat, a.split, a.model, conv=CONV, temperature=0.7, synthetic_only=a.synthetic_only)
            except BudgetError as e: stop.set(); print("[gen] BUDGET", e, flush=True); break
            except Exception as e: res.append(("rej", {"source": sid, "request": req, "why": f"solve lỗi {type(e).__name__}"})); continue
            ok, why = agree(A, B, typ, cat)
            usd = g["usd"] / max(1, len(reqs)) + A["usd"] + B["usd"]
            if not ok: res.append(("rej", {"source": sid, "type": typ, "request": req, "why": why, "usd": usd})); continue
            calls, results = A["exec_calls"], A["exec_results"]
            cc = canon_calls(drop_empty_retries(calls, results, cat), cat, CONV)
            if cc != [{"name": c["name"], "arguments": c["arguments"]} for c in calls]:   # chạy lại chuỗi đã chuẩn hoá; chỉ nhận nếu trạng thái cuối không đổi
                env = RecEnv(tool_env(a.split, sid))
                for c in cc:
                    if env.validate(c["name"], c["arguments"]).get("ok"): env.call(c["name"], c["arguments"])
                if env.get_state_hash() == A["state_hash"] and len(env.calls) == len(cc): calls, results = env.calls, env.results
            res.append(("ok", {"id": f"{sid}_G{a.seed}_{j}", "audio": None, "audio_text": req, "context": it["context"], "history": hist,
                               "label": {"tool_calls": calls, "tool_results": results},
                               "meta": {"source": sid, "split": a.split, "type": typ, "model": a.model, "usd": usd, "teacher_trace": A["trace"]}}))
        return res
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a") as fo, open(rej, "a") as fr:
        for fu in as_completed([ex.submit(job, s) for s in ids]):
            for kind, row in fu.result():
                with lock:
                    (fo if kind == "ok" else fr).write(json.dumps(row, ensure_ascii=False) + "\n"); stats[kind if kind == "ok" else "rej"] += 1
            fo.flush(); fr.flush()
            print(f"[gen] giữ {stats['ok']} / loại {stats['rej']} | chi pha ${led.spent()-start:.4f}", flush=True)
    print(f"[gen] XONG giữ {stats['ok']} loại {stats['rej']} chi pha ${led.spent()-start:.4f} tổng ${led.spent():.4f}", flush=True)

if __name__ == "__main__":
    main()
