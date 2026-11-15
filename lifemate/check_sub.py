"""Kiểm tra file nộp public: đủ dòng, id khớp, định dạng, replay state_hash bằng zaic_tools public; so khác biệt với file tham chiếu."""
import json, sys
from common import load_split, tool_env
f, ref = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
items = load_split("public_test"); ids = [x["id"] for x in items]
S = [json.loads(l) for l in open(f)]
assert len(S) == len(ids), (len(S), len(ids)); assert sorted(s["id"] for s in S) == sorted(ids)
bad = 0
for s in S:
    assert set(s) == {"id", "tool_calls", "state_hash"}, s.keys()
    env = tool_env("public_test", s["id"])
    for c in s["tool_calls"]: env.call(c["name"], c.get("arguments") or {})
    if env.get_state_hash() != s["state_hash"]: bad += 1
print(f"{f}: {len(S)} dòng, id khớp, replay hash lệch {bad}")
if bad: print("CHECK_SUB_FAIL: replay hash lệch", bad); sys.exit(2)
if ref:
    R = {json.loads(l)["id"]: json.loads(l) for l in open(ref)}
    dc = sum(1 for s in S if s["tool_calls"] != R[s["id"]]["tool_calls"]); dh = sum(1 for s in S if s["state_hash"] != R[s["id"]]["state_hash"])
    print(f"so với {ref}: khác tool_calls {dc}, khác hash {dh}; rỗng {sum(1 for s in S if not s['tool_calls'])} vs {sum(1 for r in R.values() if not r['tool_calls'])}")
