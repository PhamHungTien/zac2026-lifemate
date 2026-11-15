"""Sinh APP MỚI (schema + code mô phỏng + trạng thái) bằng LLM để tăng khả năng tổng quát hoá cho app chưa thấy.
Tạo split 'syn2' = zaic_tools(train) + các app mới. Không dùng bất kỳ thông tin nào của public/private test."""
import json, re, os, sys, shutil, random, argparse, importlib, traceback, copy, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import common
from common import load_catalog
from llm_api import chat

ROOT = common.ROOT; TR = ROOT / "train"; S2 = ROOT / "syn2"
SYS = "Bạn là kỹ sư Python và chuyên gia thiết kế API cho trợ lý giọng nói tiếng Việt. Bạn viết code chính xác, chạy được ngay."

def ref_examples():
    cat, apps = load_catalog("train")
    out = []
    for a in ["bill_payment", "calendar", "smart_home"]:
        code = open(TR / "zaic_tools" / "apps" / f"{a}.py", encoding="utf-8").read()
        out.append(f"### App mẫu: {a}\n# catalog:\n{json.dumps(apps[a], ensure_ascii=False)}\n# module apps/{a}.py:\n{code}")
    base = open(TR / "zaic_tools" / "apps" / "base.py", encoding="utf-8").read()
    return base, "\n\n".join(out)

BRAIN = """Danh sách app ĐÃ CÓ (không được trùng chức năng chính): {existing}
Hãy đề xuất {n} app MỚI, đa dạng, phổ biến trong đời sống số ở Việt Nam mà trợ lý giọng nói có thể điều khiển (đặt chỗ, dịch vụ công, sức khoẻ, giáo dục, xe cộ, thú cưng, bảo hiểm, giải trí, mua sắm, du lịch, nhà cửa, tài chính cá nhân, công việc văn phòng, cộng đồng...).
Mỗi app có 2-6 tool (vừa đọc vừa ghi). Trả về DUY NHẤT JSON: {{"apps": [{{"id": "snake_case_tiếng_anh", "name_vi": "...", "group": "...", "idea": "mô tả 1-2 câu, liệt kê tool dự kiến"}}]}}"""

DESIGN = """Thiết kế đầy đủ app MỚI sau cho bộ mô phỏng zaic_tools: {idea}

Yêu cầu:
1. "catalog": đúng định dạng như app mẫu: {{"id","name_vi","group","description","tools":[{{"name":"<id>.<tool>","kind":"read|write","description":"tiếng Việt, nêu tham số bắt buộc","parameters":{{JSON Schema: type object, properties (type, description tiếng Việt, enum nếu có, minimum...), required}},"returns":"tóm tắt","app":"<id>"}}]}}.
   - Tham số ID dùng "x-ref": "<id>.<collection>" và mô tả "ID ..., lấy từ <id>.<tool đọc>".
   - Tham số văn bản tự do (ghi chú, nội dung, tiêu đề, địa chỉ nói tự nhiên) thêm "x-match": "fuzzy".
   - Nếu cần một trong hai nhóm tham số thì dùng "x-one-of": [["a"],["b"]] trong parameters.
   - Thời điểm: ISO-8601 đủ giây + múi giờ; ngày: YYYY-MM-DD; tiền: số nguyên VND (mô tả như app mẫu).
2. "module": code Python cho apps/<id>.py theo đúng phong cách app mẫu: `from .base import App, read, write`, một lớp App với `name = "<id>"`, mỗi tool là một method có @read/@write, nhận tham số keyword mặc định None và `**_`. Dùng các helper self.read/self.create/self.patch/self.find/self.noop/self.delete của base. Không raise exception; trường hợp không làm được -> self.noop(...). Có thể đọc app khác qua self.session.states (ví dụ ví điện tử) nếu hợp lý. Chỉ dùng thư viện chuẩn.
3. "states": 4 trạng thái mẫu KHÁC NHAU (dict JSON của riêng app này, các collection với id dạng prefix_01...), dữ liệu thực tế Việt Nam (tên người, địa danh, cửa hàng, giá tiền hợp lý), đủ phong phú (mỗi collection 3-8 phần tử, có phần tử trùng tên gần giống để tạo tình huống mơ hồ), thời gian quanh tháng 9-12/2026.

Trả về DUY NHẤT JSON: {{"catalog": {{...}}, "module": "...code...", "states": [{{...}}, ...]}}

===== base.py =====
{base}

===== APP MẪU =====
{refs}
"""

def parse_json(t):
    i = t.find("{")
    if i < 0: return None
    try: return json.JSONDecoder().raw_decode(t[i:])[0]
    except Exception: return None

def setup_split():
    S2.mkdir(parents=True, exist_ok=True)
    if not (S2 / "zaic_tools").exists():
        shutil.copytree(TR / "zaic_tools", S2 / "zaic_tools", ignore=shutil.ignore_patterns("__pycache__"))
    (S2 / "apps_new").mkdir(exist_ok=True); (S2 / "syn2_environment").mkdir(exist_ok=True)

def validate_app(spec, existing):
    """Kiểm tra spec: trả về (ok, lỗi)."""
    cat = spec.get("catalog") or {}; code = spec.get("module") or ""; states = spec.get("states") or []
    aid = cat.get("id")
    if not aid or not re.fullmatch(r"[a-z][a-z0-9_]+", aid): return False, "bad id"
    if aid in existing: return False, "id exists"
    tools = cat.get("tools") or []
    if not (2 <= len(tools) <= 10): return False, "n tools"
    for t in tools:
        if not t.get("name", "").startswith(aid + ".") or t.get("kind") not in ("read", "write"): return False, f"tool name/kind {t.get('name')}"
        if (t.get("parameters") or {}).get("type") != "object": return False, "params type"
        t["app"] = aid; t.setdefault("returns", "")
    if not states or not all(isinstance(s, dict) for s in states): return False, "states"
    # nạp module trong namespace tạm
    tmp = S2 / "zaic_tools" / "apps" / f"{aid}.py"
    tmp.write_text(code, encoding="utf-8")
    try:
        sys.path.insert(0, str(S2))
        for k in [k for k in sys.modules if k == "zaic_tools" or k.startswith("zaic_tools.")]: del sys.modules[k]
        zt = importlib.import_module("zaic_tools")
        Cls = zt.APPS.get(aid)
        if Cls is None: raise RuntimeError("class not registered")
        for t in tools:
            m = t["name"].split(".", 1)[1]
            fn = getattr(Cls, m, None)
            if fn is None or getattr(fn, "kind", None) != t["kind"]: raise RuntimeError(f"method/kind mismatch {m}")
        # smoke test: gọi tool đọc không tham số bắt buộc trên mỗi state
        full_cat = {"apps": [cat]}
        for st in states:
            sample = {"id": "x", "context": {"current_time": "2026-10-15T09:00:00+07:00", "installed_apps": {aid: {"tools": [t["name"] for t in tools], "state": copy.deepcopy(st)}}}}
            sim = zt.executor.Simulator(sample, full_cat)
            for t in tools:
                if t["kind"] == "read" and not (t["parameters"].get("required")) and not t["parameters"].get("x-one-of"):
                    r = sim.call(t["name"], {})
                    if not r.get("ok"): raise RuntimeError(f"read {t['name']} failed: {r}")
                    if "message" in r and str(r.get("message", "")).startswith(("TypeError", "KeyError", "AttributeError", "ValueError", "NameError")):
                        raise RuntimeError(f"exception in {t['name']}: {r['message']}")
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return False, f"code: {str(e)[:200]}"
    finally:
        if sys.path and sys.path[0] == str(S2): sys.path.pop(0)
    return True, None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--model", default="gpt-5.5")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    setup_split()
    cat, apps = load_catalog("train")
    existing = set(apps)
    ideas_p = S2 / "ideas.json"
    if ideas_p.exists(): ideas = json.load(open(ideas_p, encoding="utf-8"))
    else:
        ideas = []
        for k in range(2):
            t, _ = chat(SYS, BRAIN.format(existing=", ".join(sorted(existing | {i["id"] for i in ideas})), n=a.n // 2), model=a.model, effort="medium")
            ideas += (parse_json(t) or {}).get("apps", [])
        ideas = [i for i in ideas if i.get("id") not in existing]
        json.dump(ideas, open(ideas_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ideas:", len(ideas), [i["id"] for i in ideas], flush=True)
    base, refs = ref_examples()
    done = {p.stem for p in (S2 / "apps_new").glob("*.json")}
    todo = [i for i in ideas if i["id"] not in done]
    def gen(idea):
        for attempt in range(2):
            t, u = chat(SYS, DESIGN.format(idea=json.dumps(idea, ensure_ascii=False), base=base, refs=refs), model=a.model, effort="high")
            spec = parse_json(t)
            if spec: return idea, spec
        return idea, None
    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(gen, i) for i in todo]
        for fu in as_completed(futs):
            idea, spec = fu.result()
            if not spec: print("NOSPEC", idea["id"], flush=True); continue
            json.dump(spec, open(S2 / f"apps_raw_{idea['id']}.json", "w", encoding="utf-8"), ensure_ascii=False)
            ok, err = validate_app(spec, existing)
            if ok:
                json.dump(spec, open(S2 / "apps_new" / f"{spec['catalog']['id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                print("OK", spec["catalog"]["id"], len(spec["catalog"]["tools"]), "tools", len(spec["states"]), "states", flush=True)
            else:
                print("BAD", idea["id"], err, flush=True)
    # ghép catalog syn2 = train + app mới
    tc = json.load(open(TR / "train_tools_catalog.json", encoding="utf-8"))
    for p in sorted((S2 / "apps_new").glob("*.json")):
        tc["apps"].append(json.load(open(p, encoding="utf-8"))["catalog"])
    json.dump(tc, open(S2 / "syn2_tools_catalog.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("catalog apps:", len(tc["apps"]), flush=True)

if __name__ == "__main__":
    main()
