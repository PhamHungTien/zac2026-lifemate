"""Client tối giản cho Meta Model API (OpenAI-compatible Chat Completions), có sổ ngân sách.
- Chỉ gọi https://api.meta.ai/v1 ; model nằm trong bảng giá dưới đây (giá từ trang Pricing 02/11/2026, USD / 1M token).
- Key đọc từ macOS Keychain (service lifemate.metaai, account pht-teacher) đúng lúc gọi; không ghi ra file/log.
- Trước mỗi request: đặt chỗ chi phí tối đa (input ước lượng + max_tokens đầu ra); sau đó quyết toán theo usage thật.
  Vượt trần -> BudgetError, không gọi. Chế độ contributor chỉ dùng khi người gọi khẳng định nội dung thuần tổng hợp (không chứa mẫu TRAIN).
- 429: chờ theo Retry-After / backoff có jitter, tối đa 6 lần. Lỗi khác: ném ra, không tự retry."""
import json, os, time, random, fcntl, subprocess, urllib.request, urllib.error, uuid
from pathlib import Path

BASE_URL = "https://api.meta.ai/v1"
# Mỗi model gắn với một nhà cung cấp; đơn vị giá theo sổ của nhà cung cấp đó (Meta: USD; ShopAIKey: credit ≈ 3.250đ, đơn giá như sổ cũ research/teacher_api).
PROVIDERS = {
    "meta": {"base": "https://api.meta.ai/v1", "kc": ("lifemate.metaai", "pht-teacher"), "unit": "USD", "extra": {}},
    "shop": {"base": "https://api.shopaikey.com/v1", "kc": ("lifemate.shopaikey", "pht-teacher"), "unit": "credit",
             "extra": {"reasoning_effort": "low", "thinking": {"type": "enabled"}, "stream": False}},
}
PRICES = {  # (input, cached_input, output) / 1M token, theo đơn vị của nhà cung cấp
    "muse-spark-1.3": (1.25, 0.15, 4.25),
    "muse-spark-1.3-contributor": (0.10, 0.002, 0.20),
    "muse-wonder-1.0": (4.00, 0.20, 20.00),
    "deepseek-v4-pro": (9.60, 9.60, 28.80),
    # 05/11: hiệu chuẩn thêm teacher (giá ước dư; GLM ước cao)
    "glm-5.3": (2.00, 2.00, 8.00),
    "gpt-5.5": (5.00, 0.50, 30.00),
}
PROVIDER_OF = {"deepseek-v4-pro": "shop", "glm-5.3": "shop", "gpt-5.5": "shop"}
MODEL_EXTRA = {"glm-5.3": {"stream": False}, "gpt-5.5": {"stream": False}}   # thay hẳn extra mặc định của nhà cung cấp
RESPONSE_IDS = {"deepseek-v4-pro": {"deepseek-v4-pro", "deepseek-v4-pro-0813", "deepseek-v4-pro-ga-260813"}}
CONTRIBUTOR = {"muse-spark-1.3-contributor"}

class BudgetError(RuntimeError): pass
class APIError(RuntimeError): pass

def get_key(provider="meta"):
    svc, acc = PROVIDERS[provider]["kc"]
    r = subprocess.run(["security", "find-generic-password", "-s", svc, "-a", acc, "-w"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip(): raise RuntimeError(f"chưa có key trong Keychain (service {svc}, account {acc})")
    return r.stdout.strip()

def est_tokens(messages):
    return int(sum(len(m.get("content") or "") for m in messages) / 2.6) + 50 * len(messages)   # tiếng Việt ~2.6 ký tự/token (ước lượng dư)

class Ledger:
    """Sổ JSON dùng chung giữa các tiến trình (khoá fcntl). cap_usd = trần tổng; reserved = đang treo."""
    def __init__(self, path, cap_usd):
        self.path = Path(path); self.cap = float(cap_usd); self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists(): self._write({"cap_usd": self.cap, "spent_usd": 0.0, "reserved": {}, "requests": 0, "by_model": {}})
    def _write(self, d):
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1)); os.replace(tmp, self.path)
    def _tx(self, fn):
        with open(str(self.path) + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            d = json.loads(self.path.read_text()); r = fn(d); self._write(d); return r
    def reserve(self, rid, usd):
        def f(d):
            cap = min(self.cap, d.get("cap_usd", self.cap))
            if d["spent_usd"] + sum(d["reserved"].values()) + usd > cap: raise BudgetError(f"vượt trần ${cap:.2f} (đã chi {d['spent_usd']:.4f})")
            d["reserved"][rid] = usd
        self._tx(f)
    def settle(self, rid, usd, model):
        def f(d):
            d["reserved"].pop(rid, None); d["spent_usd"] += usd; d["requests"] += 1
            m = d["by_model"].setdefault(model, {"usd": 0.0, "requests": 0}); m["usd"] += usd; m["requests"] += 1
        self._tx(f)
    def release(self, rid):
        self._tx(lambda d: d["reserved"].pop(rid, None))
    def spent(self):
        return json.loads(self.path.read_text())["spent_usd"]

def cost(model, usage):
    pi, pc, po = PRICES[model]
    pt = usage.get("prompt_tokens", 0) or 0; ct = usage.get("completion_tokens", 0) or 0
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens") or 0)
    return ((pt - cached) * pi + cached * pc + ct * po) / 1e6

class MetaClient:
    def __init__(self, ledger, timeout=180):
        self.ledger, self.timeout = ledger, timeout; self._key = None
    def chat(self, messages, model="muse-spark-1.3", max_tokens=1024, temperature=0.0, synthetic_only=False, extra=None, tools=None):
        if model not in PRICES: raise ValueError(f"model ngoài danh sách giá: {model}")
        if model in CONTRIBUTOR and not synthetic_only: raise ValueError("contributor mode chỉ cho nội dung thuần tổng hợp (không chứa mẫu TRAIN)")
        pi, pc, po = PRICES[model]; rid = uuid.uuid4().hex
        self.ledger.reserve(rid, ((est_tokens(messages) + (len(json.dumps(tools)) // 3 if tools else 0)) * pi + max_tokens * po) / 1e6 * 1.3)
        prov = PROVIDER_OF.get(model, "meta"); P = PROVIDERS[prov]
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        body.update(MODEL_EXTRA.get(model, P["extra"]))
        if tools: body["tools"] = tools
        if extra: body.update(extra)
        if self._key is None: self._key = {}
        if prov not in self._key: self._key[prov] = get_key(prov)
        delay = 0.5
        try:
            for attempt in range(7):
                req = urllib.request.Request(P["base"] + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                             headers={"Authorization": "Bearer " + self._key[prov], "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as r:
                        resp = json.loads(r.read().decode())
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 429 and attempt < 6:
                        ra = e.headers.get("Retry-After"); time.sleep(float(ra) if ra else delay + random.random() * delay); delay *= 2; continue
                    msg = e.read().decode(errors="replace")[:500]
                    raise APIError(f"HTTP {e.code}: {msg}") from None
        except Exception:
            self.ledger.release(rid); raise
        usage = resp.get("usage") or {}
        if not usage: self.ledger.release(rid); raise APIError("phản hồi thiếu usage -> dừng để không chi mù")
        if model in RESPONSE_IDS and resp.get("model") not in RESPONSE_IDS[model]:
            self.ledger.settle(rid, cost(model, usage), model); raise APIError(f"model trả về khác model yêu cầu: {resp.get('model')}")
        c = cost(model, usage); self.ledger.settle(rid, c, model)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        return {"text": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or [], "usage": usage, "usd": c, "model": resp.get("model"),
                "finish": (resp.get("choices") or [{}])[0].get("finish_reason")}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--ledger", default="research/distill/meta_ledger.json"); ap.add_argument("--cap", type=float, default=50.0)
    ap.add_argument("--model", default="muse-spark-1.3"); a = ap.parse_args()
    cl = MetaClient(Ledger(a.ledger, a.cap))
    r = cl.chat([{"role": "user", "content": "Trả lời đúng một từ: thủ đô của Việt Nam là gì?"}], model=a.model, max_tokens=64, synthetic_only=True)
    print(json.dumps({k: r[k] for k in ("text", "usage", "usd", "model", "finish")}, ensure_ascii=False))
