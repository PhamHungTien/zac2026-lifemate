"""Agent dạng state machine để chạy nhiều mẫu song song (vLLM batch). Logic giống agent.py."""
import json
from prompt import build_messages, fmt_call, fmt_result
from agent import parse_calls, render_chat

class Episode:
    def __init__(self, item, env, catalog, user_texts, request_text, max_steps=10, max_fix=3, allow_write_repeat=0):
        self.item, self.env, self.catalog = item, env, catalog
        self.msgs = build_messages(item, catalog, user_texts, request_text)
        self.seen, self.fixes, self.steps, self.done = set(), 0, 0, False
        self.max_steps, self.max_fix = max_steps, max_fix
        self.trace = []
        self.allow_write_repeat = allow_write_repeat   # 0 = chặn mọi call trùng (cũ); k>0 = cho lặp call GHI đã thành công tối đa k lần
        self.ok_count = {}

    def prompt(self):
        return render_chat(self.msgs)

    def feed(self, out):
        self.trace.append(out); self.steps += 1
        calls = parse_calls(out, self.catalog)
        if not calls:
            self.done = True; return
        import re as _re
        th = _re.search(r"<think>(.*?)</think>", out, _re.S)
        pre = f"<think>{th.group(1).strip()}</think>\n" if th else ""
        self.msgs.append({"role": "assistant", "content": pre + "\n".join(fmt_call(c) for c in calls)})
        results = []
        for c in calls:
            key = json.dumps(c, sort_keys=True, ensure_ascii=False)
            v = self.env.validate(c["name"], c["arguments"]) if c["name"] != "__bad__" else {"ok": False, "error": "tool_call không phải JSON hợp lệ"}
            if not v["ok"]:
                results.append({"ok": False, "error": v["error"] + " (call KHÔNG được thực hiện, hãy sửa)"}); self.fixes += 1; continue
            is_write = self.catalog.get(c["name"], {}).get("kind") == "write"
            if key in self.seen:
                n_ok = self.ok_count.get(key, 0)
                if not (self.allow_write_repeat and is_write and 0 < n_ok < self.allow_write_repeat):
                    results.append({"ok": False, "error": "call này đã thực hiện rồi"}); self.fixes += 1; continue
            self.seen.add(key)
            r = self.env.call(c["name"], c["arguments"]); results.append(r)
            if r.get("ok") and r.get("done") is not False: self.ok_count[key] = self.ok_count.get(key, 0) + 1
            if c["name"] == "sys.ask_missing_info":
                self.done = True; return
        if self.steps >= self.max_steps or self.fixes > self.max_fix:
            self.done = True; return
        self.msgs.append({"role": "user", "content": "\n".join(fmt_result(r) for r in results)})

# E77 (09/11): chốt chặn/gợi ý tất định lúc chạy — CHỈ bật khi có biến môi trường; không bật thì hành vi y hệt bản 74,40.
import os as _os
if any(_os.environ.get(k) == "1" for k in ("RUNTIME_GUARDS", "GUARD_XREF", "GUARD_BAL", "HINT_BILL", "HINT_GOLD")):
    from runtime_guards import GuardedEpisode as Episode  # noqa: E402,F811
