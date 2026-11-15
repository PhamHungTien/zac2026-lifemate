"""Tiện ích chung: đường dẫn, nạp dữ liệu, ToolEnv theo split."""
import json, sys, importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "train+public_test"   # chứa train/ public_test/ (private_test/ sau này)

def set_root(p):
    global ROOT
    ROOT = Path(p)

def load_split(split):
    return [json.loads(l) for l in open(ROOT / split / f"{split}.jsonl", encoding="utf-8") if l.strip()]

def load_catalog(split):
    cat = json.load(open(ROOT / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {t["name"]: t for a in cat["apps"] for t in a["tools"]}, {a["id"]: a for a in cat["apps"]}

_zt = {}
def zaic(split):
    """Nạp gói zaic_tools riêng của từng split (các split có bản khác nhau)."""
    if split not in _zt:
        for k in [k for k in sys.modules if k == "zaic_tools" or k.startswith("zaic_tools.")]:
            del sys.modules[k]
        sys.path.insert(0, str(ROOT / split))
        _zt[split] = importlib.import_module("zaic_tools")
        sys.path.pop(0)
    return _zt[split]

def tool_env(split, sid):
    return zaic(split).ToolEnv(split, sid, root=ROOT)
