"""Chuyển dữ liệu tổng hợp (định dạng mẫu train + label.tool_calls/tool_results) thành ví dụ SFT định dạng C 'dualgold'
(hai ô nhận dạng đều là văn bản sạch, vì mẫu tổng hợp chưa có audio), cùng hàm segments() và prompt với build_sft.py.
Rồi chèn vào file SFT gốc ở vị trí ngẫu nhiên cố định (seed), GIỮ NGUYÊN thứ tự các ví dụ gốc -> thay đổi duy nhất là thêm dữ liệu.
python build_extra_dual.py base_sft.jsonl extra_items.jsonl out_sft.jsonl [seed] [--aug]"""
import json, sys, random
import prompt as _pr
from common import load_catalog
from build_sft import segments
from rename import augment
_pr.enable_dual()
base, extra, out = sys.argv[1], sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
AUG = '--aug' in sys.argv   # thêm biến thể đổi tên (rename.augment) như build_sft 'aug'
_cats = {}
def cat_for(it):
    """Catalog theo split nguồn của item (gộp với train; tool chung giống hệt nhau) — split syn15 có 34 tool của app chỉ có ở public."""
    sp = (it.get("meta") or {}).get("split") or "train"
    if sp not in _cats:
        c = dict(load_catalog("train")[0])
        if sp != "train": c.update(load_catalog(sp)[0])
        _cats[sp] = c
    return _cats[sp]
B = [l.rstrip("\n") for l in open(base, encoding="utf-8")]
E = []
for k, l in enumerate(open(extra, encoding="utf-8")):
    it = json.loads(l)
    if "asr" in it:   # mẫu có transcript ASR thật (vd. nhãn giả public): dùng đúng đầu vào lúc inference
        ut = [_pr.dual_text(*x) for x in it["asr"]["history"]]; rt = _pr.dual_text(*it["asr"]["request"])
    else:
        ut = [_pr.dual_text(h.get("audio_text", ""), h.get("audio_text", "")) for h in it["history"] if h["role"] == "user"]
        rt = _pr.dual_text(it["audio_text"], it["audio_text"])
    cat = cat_for(it)
    E.append(json.dumps({"id": it["id"], "segments": segments(it, cat, ut, rt, shuffle_tools_seed=1_000_000 + k)}, ensure_ascii=False))
    if AUG:
        it2, cat2 = augment(it, cat, random.Random(seed * 7919 + 2_000_000 + k))
        E.append(json.dumps({"id": it["id"] + "_aug", "segments": segments(it2, cat2, ut, rt, shuffle_tools_seed=2_000_000 + k)}, ensure_ascii=False))
rnd = random.Random(seed); pos = sorted(rnd.randrange(len(B) + 1) for _ in E); rnd.shuffle(E)
res = []; j = 0
for i, b in enumerate(B + [None]):
    while j < len(pos) and pos[j] == i: res.append(E[j]); j += 1
    if b is not None: res.append(b)
SB = set(B); assert len(res) == len(B) + len(E) and [r for r in res if r in SB] == B
open(out, "w", encoding="utf-8").write("\n".join(res) + "\n")
print(f"gốc {len(B)} + thêm {len(E)} = {len(res)} -> {out}")
