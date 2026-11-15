"""Chấm điểm local đúng theo công thức BTC: state_hash phải khớp, sau đó F1 trên tool call (fuzzy: token-F1 > 0.6)."""
import json, re, unicodedata, argparse, collections
from common import load_split, load_catalog, tool_env, zaic

def _toks(s):
    s = unicodedata.normalize("NFC", str(s).lower())
    return re.findall(r"[^\W_]+", s)

def token_f1(a, b):
    ta, tb = _toks(a), _toks(b)
    if not ta and not tb: return 1.0
    common = sum((collections.Counter(ta) & collections.Counter(tb)).values())
    if common == 0: return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)

def norm_val(v):
    if isinstance(v, str): return unicodedata.normalize("NFC", v)
    if isinstance(v, list): return [norm_val(x) for x in v]
    if isinstance(v, dict): return {k: norm_val(x) for k, x in v.items()}
    return v

def call_match(sub, gold, fuzzy):
    if sub.get("name") != gold["name"]: return False
    sa, ga = sub.get("arguments") or {}, gold.get("arguments") or {}
    if set(sa) != set(ga): return False
    fz = fuzzy.get(gold["name"], set())
    for k, gv in ga.items():
        sv = sa[k]
        if k in fz:
            if token_f1(sv, gv) <= 0.6: return False
        elif norm_val(sv) != norm_val(gv):
            return False
    return True

def fuzzy_map(catalog):
    return {n: {p for p, s in t["parameters"].get("properties", {}).items() if s.get("x-match") == "fuzzy"} for n, t in catalog.items()}

def f1_calls(sub_calls, gold_calls, fuzzy):
    if not gold_calls: return 1.0 if not sub_calls else 0.0
    used, M = set(), 0
    for s in sub_calls:
        for j, g in enumerate(gold_calls):
            if j not in used and call_match(s, g, fuzzy):
                used.add(j); M += 1; break
    U = len(sub_calls) - M
    if M == 0: return 0.0
    P, R = M / (M + U), M / len(gold_calls)
    return 2 * P * R / (P + R)

def gold_hash(split, item):
    env = tool_env(split, item["id"])
    for c in item["label"]["tool_calls"]:
        env.call(c["name"], c["arguments"])
    return env.get_state_hash()

def replay_hash(split, sid, calls):
    env = tool_env(split, sid)
    for c in calls:
        env.call(c.get("name", ""), c.get("arguments") or {})
    return env.get_state_hash()

def score(split, items, subs, verbose=False):
    """subs: {id: {"tool_calls":..., "state_hash":...}} ; items cần label (train/dev)."""
    catalog, _ = load_catalog(split); fz = fuzzy_map(catalog)
    rows = []
    for it in items:
        s = subs.get(it["id"])
        gold = it["label"]["tool_calls"]
        if s is None: rows.append((it["id"], 0.0, False, 0.0)); continue
        h_ok = replay_hash(split, it["id"], s["tool_calls"]) == gold_hash(split, it)
        f = f1_calls(s["tool_calls"], gold, fz)
        rows.append((it["id"], f if h_ok else 0.0, h_ok, f))
    n = len(rows)
    tot = sum(r[1] for r in rows) / max(n, 1)
    if verbose:
        print(f"score={100*tot:.2f}  hash_ok={100*sum(r[2] for r in rows)/n:.1f}%  f1(no-hash)={100*sum(r[3] for r in rows)/n:.2f}  n={n}")
    return tot, rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("sub"); ap.add_argument("--split", default="train")
    a = ap.parse_args()
    items = load_split(a.split)
    subs = {json.loads(l)["id"]: json.loads(l) for l in open(a.sub, encoding="utf-8")}
    items = [it for it in items if it["id"] in subs]
    score(a.split, items, subs, verbose=True)
