"""Chuẩn hoá quỹ đạo teacher theo quy ước nhãn TRAIN: với call ĐỌC, bỏ tham số tuỳ chọn hiếm gặp trong nhãn (<15%), bỏ call đọc trùng lặp
sau khi chuẩn hoá. Chỉ áp dụng cho call đọc (không đổi trạng thái); người gọi phải chạy lại cả chuỗi trong ToolEnv mới và kiểm state_hash."""
import json
def canon_calls(calls, cat, conv):
    out, seen = [], set()
    for c in calls:
        t = cat.get(c["name"], {}); a = dict(c.get("arguments") or {})
        if t.get("kind") == "read" and c["name"] in conv:
            req = set(t["parameters"].get("required", []))
            for k in list(a):
                if k not in req and k in conv[c["name"]]["rare"]: a.pop(k)
        cc = {"name": c["name"], "arguments": a}; key = json.dumps(cc, sort_keys=True, ensure_ascii=False)
        if t.get("kind") == "read" and key in seen: continue
        seen.add(key); out.append(cc)
    return out


def _empty(r):
    return isinstance(r, dict) and any(isinstance(v, list) for v in r.values()) and all(not v for v in r.values() if isinstance(v, list))

def drop_empty_retries(calls, results, cat):
    """Bỏ call ĐỌC lặp lại cùng tool ngay sau một lần trả rỗng (teacher hay nới query thử lại; nhãn TRAIN gần như không làm vậy: 1/1545 mẫu).
    Chỉ đụng call đọc; người gọi vẫn phải chạy lại chuỗi và kiểm state_hash."""
    out, prev_empty = [], None
    for c, r in zip(calls, results):
        kind = cat.get(c["name"], {}).get("kind")
        if kind == "read" and prev_empty == c["name"]: continue
        out.append(c)
        prev_empty = c["name"] if kind == "read" and _empty(r) else None
    return out
