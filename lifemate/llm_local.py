"""Teacher TỰ HOST (thay llm_api): gọi server vLLM OpenAI-compatible trên lab (mặc định Qwen/Qwen3.6-27B-FP8, Apache-2.0).
Cùng chữ ký chat(system, user, model, effort, ...) -> (text, usage{input_tokens, output_tokens}) như llm_api.chat.
Dùng: LOCAL_LLM_URL (mặc định http://127.0.0.1:8027/v1), LOCAL_LLM_MODEL (tên served-model), LOCAL_LLM_THINK=0/1."""
import json, os, time, urllib.request

URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8027/v1")
NAME = os.environ.get("LOCAL_LLM_MODEL", "teacher")
THINK = os.environ.get("LOCAL_LLM_THINK", "0") == "1"

def chat(system, user, model=None, effort="medium", retries=3, timeout=900, verbosity="medium", **kw):
    body = {"model": NAME, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.7, "top_p": 0.9, "max_tokens": int(os.environ.get("LOCAL_LLM_MAXTOK", "6144")),
            "chat_template_kwargs": {"enable_thinking": THINK}}
    err = None
    for k in range(retries):
        try:
            req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=timeout))
            t = r["choices"][0]["message"].get("content") or ""
            if "</think>" in t: t = t.split("</think>", 1)[1]
            u = r.get("usage", {})
            return t, {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
        except Exception as e:
            err = e; time.sleep(5 * (k + 1))
    raise RuntimeError(f"local LLM lỗi: {err}")
