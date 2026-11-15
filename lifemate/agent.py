"""Vòng lặp agent: LLM sinh <tool_call> -> validate (không log) -> env.call -> trả kết quả -> ... đến khi dừng."""
import json, re, copy
from prompt import build_messages, fmt_call, fmt_result

TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PA_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)

def render_chat(msgs, think_stub=False):
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    s += "<|im_start|>assistant\n"
    if think_stub: s += "<think>\n\n</think>\n\n"
    return s

def _coerce(v, schema):
    t = (schema or {}).get("type")
    if t == "string": return v
    try: return json.loads(v)
    except Exception: return v

def parse_calls(text, catalog):
    calls = []
    for blk in TC_RE.findall(text):
        blk = blk.strip()
        if blk.startswith("{"):
            try:
                o = json.loads(blk)
                calls.append({"name": o.get("name", ""), "arguments": o.get("arguments") or o.get("parameters") or {}})
                continue
            except Exception:
                # thử cắt đến dấu } cuối
                try:
                    o = json.loads(blk[:blk.rfind("}") + 1]); calls.append({"name": o.get("name", ""), "arguments": o.get("arguments") or {}}); continue
                except Exception: calls.append({"name": "__bad__", "arguments": {"raw": blk}}); continue
        m = FN_RE.search(blk)
        if m:
            name = m.group(1).strip(); props = catalog.get(name, {}).get("parameters", {}).get("properties", {})
            args = {k: _coerce(v.strip(), props.get(k)) for k, v in PA_RE.findall(m.group(2))}
            calls.append({"name": name, "arguments": args})
    return calls

class Agent:
    def __init__(self, llm, catalog, max_steps=10, max_fix=2, think_stub=False):
        self.llm, self.catalog, self.max_steps, self.max_fix, self.think_stub = llm, catalog, max_steps, max_fix, think_stub

    def run(self, item, env, user_texts, request_text, trace=None):
        msgs = build_messages(item, self.catalog, user_texts, request_text)
        seen = set(); fixes = 0
        for step in range(self.max_steps):
            out = self.llm.generate(render_chat(msgs, self.think_stub))
            if trace is not None: trace.append(out)
            calls = parse_calls(out, self.catalog)
            if not calls: break
            msgs.append({"role": "assistant", "content": "\n".join(fmt_call(c) for c in calls)})
            results, stop = [], False
            for c in calls:
                key = json.dumps(c, sort_keys=True, ensure_ascii=False)
                v = env.validate(c["name"], c["arguments"]) if c["name"] != "__bad__" else {"ok": False, "error": "tool_call không phải JSON hợp lệ"}
                if not v["ok"]:
                    results.append({"ok": False, "error": v["error"] + " (call KHÔNG được thực hiện, hãy sửa)"}); fixes += 1; continue
                if key in seen:   # không lặp lại call y hệt
                    results.append({"ok": False, "error": "call này đã thực hiện rồi"}); fixes += 1; continue
                seen.add(key)
                r = env.call(c["name"], c["arguments"]); results.append(r)
                if c["name"] == "sys.ask_missing_info": stop = True; break
            if stop or fixes > self.max_fix + 3: break
            msgs.append({"role": "user", "content": "\n".join(fmt_result(r) for r in results)})
        return msgs
