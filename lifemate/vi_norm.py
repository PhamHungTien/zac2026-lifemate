"""Chuẩn hoá văn bản tiếng Việt để chấm WER: chữ thường, bỏ dấu câu, CHUYỂN chữ số thành chữ đọc (không xoá số), thống nhất biến thể đọc số."""
import re, unicodedata
U = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
def _3(n, full):
    h, t, u = n // 100, (n // 10) % 10, n % 10; w = []
    if full or h: w += [U[h], "trăm"]
    if t == 0:
        if u and (full or h): w += ["linh", U[u]]
        elif u: w.append(U[u])
    elif t == 1: w += ["mười"] + ([U[u]] if u else [])
    else: w += [U[t], "mươi"] + ([U[u]] if u else [])
    return w
def read_int(n):
    if n == 0: return ["không"]
    g = []; units = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ"]; i = 0
    while n: g.append(n % 1000); n //= 1000
    w = []
    for k in range(len(g) - 1, -1, -1):
        if g[k] == 0: continue
        w += _3(g[k], full=(k < len(g) - 1)) + ([units[k]] if units[k] else [])
    return w
CANON = {"ngàn": "nghìn", "chục": "mươi", "lẻ": "linh", "tỉ": "tỷ", "mốt": "một", "lăm": "năm", "nhăm": "năm", "tư": "bốn", "bẩy": "bảy", "rưỡi": "ba mươi"}
def norm(s):
    s = unicodedata.normalize("NFC", str(s).lower())
    s = re.sub(r"(\d)[.,](?=\d{3}\b)", r"\1", s)                 # 1.200.000 -> 1200000
    s = re.sub(r"(\d+)\s*h\b", r"\1 giờ", s); s = re.sub(r"(\d+):(\d+)", r"\1 giờ \2", s); s = s.replace("%", " phần trăm ")
    s = re.sub(r"[^\w\s]", " ", s)
    out = []
    for w in s.split():
        if w.isdigit() and len(w) <= 12: out += read_int(int(w))
        else: out.append(w)
    return [CANON.get(w, w) for w in out]
