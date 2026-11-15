"""Hạ tầng RL (E29): pool prompt, Episode, phần thưởng kiểm chứng được, segments cho cập nhật kiểu GRPO.
CHỈ dữ liệu hợp lệ: TRAIN ngoài dev (transcript ASR cross-fit xf_all + Gipformer) và dữ liệu teacher tổng hợp (split train/syn15). KHÔNG public."""
import json, sys, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import prompt as _pr
from common import load_split, load_catalog, tool_env
from agent_batch import Episode
from agent import render_chat
from scorer import fuzzy_map, f1_calls

_cats, _fz = {}, {}
def cat_for(split):
    if split not in _cats:
        c = dict(load_catalog("train")[0])
        if split != "train": c.update(load_catalog(split)[0])
        _cats[split] = c; _fz[split] = fuzzy_map(c)
    return _cats[split]

def clean_item(it):
    x = json.loads(json.dumps(it))
    for k in ("label", "audio_text", "meta", "asr"): x.pop(k, None)
    for h in x.get("history", []): h.pop("audio_text", None)
    return x

def build_pool(train_ids, asr1, asr2, gen_files, dev_ids):
    _pr.enable_dual(); pool = []
    A1, A2 = json.load(open(asr1)), json.load(open(asr2)); dev = set(open(dev_ids).read().split())
    tr = {x["id"]: x for x in load_split("train")}
    for sid in open(train_ids).read().split():
        if sid in dev or sid not in tr: continue
        it = tr[sid]; d = lambda au: _pr.dual_text(A1[au], A2[au])
        pool.append({"pid": sid, "split": "train", "source": sid, "item": clean_item(it),
                     "user_texts": [d(h["audio"]) for h in it["history"] if h["role"] == "user"], "request": d(it["audio"]),
                     "gold_calls": it["label"]["tool_calls"]})
    for f in gen_files:
        for l in open(f):
            it = json.loads(l); m = it["meta"]
            if m["split"] == "public_test": raise SystemExit("CẤM dữ liệu public trong pool RL")
            if "asr" in it: ut = [_pr.dual_text(*x) for x in it["asr"]["history"]]; rq = _pr.dual_text(*it["asr"]["request"])
            else: ut = [_pr.dual_text(h["audio_text"], h["audio_text"]) for h in it["history"] if h["role"] == "user"]; rq = _pr.dual_text(it["audio_text"], it["audio_text"])
            pool.append({"pid": it["id"], "split": m["split"], "source": m["source"], "item": clean_item(it), "user_texts": ut, "request": rq,
                         "gold_calls": it["label"]["tool_calls"]})
    return pool

def gold_hash(e):
    env = tool_env(e["split"], e["source"])
    for c in e["gold_calls"]: env.call(c["name"], c["arguments"])
    return env.get_state_hash()

def new_episode(e):
    _pr.enable_dual()
    ep = Episode(e["item"], tool_env(e["split"], e["source"]), cat_for(e["split"]), e["user_texts"], e["request"])
    ep.n0 = len(ep.msgs); ep.final = None
    return ep

def feed(ep, out):
    ep.feed(out)
    if ep.done and ep.trace and ep.final is None:
        last = ep.trace[-1]
        from agent import parse_calls
        if not parse_calls(last, ep.catalog): ep.final = last.strip()

def reward(e, ep, ghash):
    calls = ep.env.get_tool_calls(); h = ep.env.get_state_hash()
    f1 = f1_calls(calls, e["gold_calls"], _fz[e["split"]]); ok = h == ghash
    return (f1 if ok else 0.0), ok, f1, calls

def segments(ep):
    """Chuỗi huấn luyện: ngữ cảnh ban đầu (0) + mỗi lượt assistant do model sinh (1) + kết quả tool (0) + câu trả lời cuối (1)."""
    segs = [[render_chat(ep.msgs[:ep.n0])[: -len("<|im_start|>assistant\n")], 0]]
    for m in ep.msgs[ep.n0:]:
        if m["role"] == "assistant": segs += [["<|im_start|>assistant\n", 0], [m["content"] + "<|im_end|>", 1], ["\n", 0]]
        else: segs.append([f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", 0])
    if ep.final is not None: segs += [["<|im_start|>assistant\n", 0], [ep.final + "<|im_end|>", 1]]
    return segs

def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
