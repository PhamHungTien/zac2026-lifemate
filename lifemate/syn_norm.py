"""E9: chuẩn hoá nhãn dữ liệu tổng hợp (q3_v5: syn_all_v1 split 'syn', syn2_v1 split 'syn2') về QUY ƯỚC tham số của nhãn BTC.
Phân tích 29/10: v5 thêm tham số tuỳ chọn mà nhãn gốc không có (giá trị mặc định kiểu mode=vacuum, repeat=once, priority=normal;
bộ lọc đọc không ai yêu cầu) -> F1 giảm dù trạng thái đúng hơn.
Luật (chỉ đụng tham số TUỲ CHỌN; không đụng required, không đổi giá trị). Call GHI: chỉ bỏ enum kiểu mặc định (once/normal/...) không có căn cứ.\nCall ĐỌC:
  0. Call ĐỌC có thống kê (>= 5 lần) mà nhãn điền khoá < 10%: luôn bỏ.
  1. Có thống kê nhãn split TRAIN (tool dùng >= 3 lần): giữ nếu tỉ lệ nhãn điền khoá đó >= 0.3; ngược lại giữ chỉ khi có căn cứ trong lời nói.
  2. Không có thống kê (app tự sinh / app không có mẫu train): CHỈ bỏ enum kiểu mặc định không có căn cứ (khớp chữ không nhận ra 'cho thuê'->rent).
  Căn cứ: chuỗi -> >= 60% từ có trong lời nói; enum -> giá trị hoặc nghĩa tiếng Việt trong mô tả schema ("mop: lau") có trong lời nói;
  ngày giờ ISO -> lời nói có từ chỉ thời gian; số -> lời nói có chữ số/từ chỉ số; bool/list -> giữ nếu có thống kê >= 0.3, ngược lại theo chuỗi.
Sau đó REPLAY trong zaic_tools của split; loại mẫu nếu một call trước ok/done nay hỏng. Ghi tool_results + final_state mới.
Chỉ dùng nhãn split TRAIN (1093 mẫu) để lấy thống kê; không dùng dev/public/private.
python syn_norm.py --inp ../syn_all_v1.jsonl --split syn --out ../sft/syn_norm.jsonl"""
import json, re, argparse, collections, unicodedata
import common
from common import load_split, load_catalog, tool_env
TIMEW = {"giờ", "mai", "nay", "mốt", "thứ", "tuần", "tháng", "ngày", "sáng", "chiều", "tối", "trưa", "đêm", "phút", "năm", "sau", "trước", "kia", "chủ", "nhật", "lúc", "rưỡi"}
NUMW = set("không một hai ba bốn năm sáu bảy tám chín mười mươi trăm nghìn ngàn triệu tỷ linh lẻ rưỡi chục".split())
VI = {"high": ["cao", "gấp", "quan trọng"], "low": ["thấp"], "normal": ["bình thường"], "daily": ["hằng ngày", "hàng ngày", "mỗi ngày", "ngày nào"], "weekly": ["hằng tuần", "hàng tuần", "mỗi tuần", "tuần nào"],
      "monthly": ["hằng tháng", "hàng tháng", "mỗi tháng"], "cash": ["tiền mặt"], "ewallet": ["ví"], "card": ["thẻ"], "economy": ["phổ thông"], "business": ["thương gia"],
      "motorbike": ["xe máy"], "car": ["ô tô", "oto", "xe hơi"], "walk": ["đi bộ"], "transit": ["xe buýt", "công cộng", "buýt"], "bike": ["xe đạp"], "mop": ["lau"], "both": ["hút và lau", "vừa hút"],
      "vacuum": ["hút bụi"], "light": ["đèn"], "fan": ["quạt"], "climate": ["điều hoà", "điều hòa", "máy lạnh"], "curtain": ["rèm"], "done": ["xong", "hoàn thành"], "open": ["chưa xong", "chưa làm"]}
DEFAULTISH = {"once", "normal", "open", "vacuum", "all", "any", "none", "default", "standard", "medium", "economy", "auto"}
def toks(s): return re.findall(r"\w+", unicodedata.normalize("NFC", str(s)).lower())
def train_stats():
    ids = set(open("../splits_train.txt").read().split()); n = collections.Counter(); p = collections.Counter()
    for it in load_split("train"):
        if it["id"] not in ids: continue
        calls = list(it["label"]["tool_calls"])   # CHỈ lượt cuối (lượt được chấm): call trong lịch sử theo quy ước khác (vd get_status room 48% ở lịch sử vs 7% lượt cuối)
        for c in calls:
            n[c["name"]] += 1
            for k in (c.get("arguments") or {}): p[(c["name"], k)] += 1
    return n, p
def grounded(v, spec, text, tset):
    if isinstance(v, bool) or v is None: return False
    if isinstance(v, (int, float)): return bool(re.search(r"\d", text)) or bool(tset & NUMW)
    if isinstance(v, list): return all(grounded(x, spec.get("items", {}), text, tset) for x in v) if v else False
    if isinstance(v, dict): return False
    s = str(v)
    if "enum" in spec:
        if s.lower() in text or any(w in text for w in VI.get(s.lower(), [])): return True
        d = spec.get("description", "")
        m = re.search(re.escape(s) + r"\s*[:=]\s*([^;,.()]+)", d)
        if m and any(w in text for w in [m.group(1).strip().lower()] + [x.strip().lower() for x in m.group(1).split("/")]): return True
        return False
    if re.match(r"\d{4}-\d{2}-\d{2}", s): return bool(tset & TIMEW) or bool(re.search(r"\d", text))
    vt = [t for t in toks(s) if len(t) > 1 or t.isdigit()]
    if not vt: return False
    return sum(t in tset for t in vt) / len(vt) >= 0.6
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inp", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cat, _ = load_catalog(a.split); N, P = train_stats()
    out = []; st = collections.Counter(); dropped = collections.Counter()
    for l in open(a.inp, encoding="utf-8"):
        it = json.loads(l); st["mẫu"] += 1
        text = " ".join([it.get("audio_text", "")] + [h.get("audio_text", "") or h.get("text", "") for h in it["history"] if h["role"] == "user"]).lower()
        text = unicodedata.normalize("NFC", text); tset = set(toks(text))
        new = []; changed = False
        prior = json.dumps([h.get("tool_results") for h in it["history"] if h["role"] == "assistant"], ensure_ascii=False)
        for ci, c in enumerate(it["label"]["tool_calls"]):
            seen = prior + json.dumps(it["label"]["tool_results"][:ci], ensure_ascii=False)   # giá trị lấy từ kết quả tool trước = có căn cứ
            sch = cat.get(c["name"], {}).get("parameters", {}); req = set(sch.get("required", [])); props = sch.get("properties", {})
            args = dict(c.get("arguments") or {})
            for k in list(args):
                if k in req or k not in props: continue
                n = N.get(c["name"], 0); rate = P.get((c["name"], k), 0) / n if n >= 3 else None
                kind = cat.get(c["name"], {}).get("kind", "write"); g = grounded(args[k], props[k], text, tset) or (isinstance(args[k], str) and len(args[k]) >= 3 and json.dumps(args[k], ensure_ascii=False) in seen)
                if rate is None: keep = g or "enum" not in props[k] or str(args[k]).lower() not in DEFAULTISH   # không có thống kê train: chỉ bỏ enum kiểu mặc định
                elif kind == "read" and n >= 5 and rate < 0.1: keep = False   # bộ lọc đọc mà nhãn train gần như không điền, kể cả khi lời nói có nhắc (vd get_status room 54/59 lần bỏ)            # bộ lọc đọc mà nhãn train gần như không bao giờ điền
                elif rate is not None and rate >= 0.3: keep = True
                elif kind != "read": keep = g or "enum" not in props[k] or str(args[k]).lower() not in DEFAULTISH   # call ghi: CHỈ bỏ enum kiểu mặc định không có căn cứ
                else: keep = g
                if not keep: del args[k]; changed = True; dropped[(c["name"].split(".")[0] if rate is None else c["name"], k)] += 1; st["khoá bỏ"] += 1
            new.append({"name": c["name"], "arguments": args})
        if not changed:
            out.append(it); st["giữ nguyên"] += 1; continue
        env = tool_env(a.split, it["id"]); res = []; bad = False
        for c, r0 in zip(new, it["label"]["tool_results"]):
            r = env.call(c["name"], c["arguments"]); res.append(r)
            if (r0 or {}).get("ok", True) and not r.get("ok", True): bad = True
            if (r0 or {}).get("done", True) is not False and r.get("done", True) is False: bad = True
        if len(new) > len(it["label"]["tool_results"]): bad = True
        if bad: st["loại (replay hỏng)"] += 1; continue
        it = json.loads(json.dumps(it)); it["label"] = {"tool_calls": new, "tool_results": res, "final_state": env.get_state()}
        it["norm"] = "syn_norm"; out.append(it); st["đã chuẩn hoá"] += 1
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(dict(st)); print("khoá bỏ nhiều nhất:", dropped.most_common(15))
if __name__ == "__main__":
    main()
