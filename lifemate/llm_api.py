"""Client gọi teacher qua API (Responses API, stream) — CHỈ dùng lúc phát triển để sinh dữ liệu train; KHÔNG dùng lúc suy luận.
Endpoint và khoá lấy từ biến môi trường LLM_API_BASE, LLM_API_KEY (không đóng gói khoá). Bản gốc lúc sinh dữ liệu gọi qua một proxy
riêng (cùng giao thức, có thêm một câu mở đầu hệ thống cố định của proxy); dữ liệu đã sinh được đóng kèm trong data_clean/ nên không cần gọi lại."""
import json, os, time, uuid, urllib.request
BASE = os.environ.get("LLM_API_BASE", "")
KEY = os.environ.get("LLM_API_KEY", "")

def chat(system, user, model="gpt-5.5", effort="medium", retries=4, timeout=600, verbosity="medium"):
    if not BASE: raise RuntimeError("chưa đặt LLM_API_BASE")
    sid = str(uuid.uuid4())
    body = {"model": model, "stream": True, "store": False,
            "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": system}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": user}]}],
            "reasoning": {"effort": effort}, "prompt_cache_key": sid, "text": {"verbosity": verbosity}}
    hdr = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json", "accept": "text/event-stream"}
    last = None
    for t in range(retries):
        try:
            req = urllib.request.Request(BASE.rstrip("/") + "/responses", data=json.dumps(body).encode(), headers=hdr)
            text, usage = [], {}
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"): continue
                    try: ev = json.loads(line[5:].strip())
                    except Exception: continue
                    if ev.get("type") == "response.output_text.delta": text.append(ev.get("delta", ""))
                    elif ev.get("type") == "response.completed": usage = ev.get("response", {}).get("usage", {})
                    elif ev.get("type") in ("response.failed", "error"): raise RuntimeError(json.dumps(ev)[:500])
            return "".join(text), usage
        except Exception as e:
            last = e; time.sleep(5 * (t + 1))
    raise RuntimeError(f"API lỗi: {last}")
