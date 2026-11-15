"""CPU-only unit tests for the agent core (no model, no GPU)."""
import compileall, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lifemate"))

import prompt                     # noqa: E402
from agent import parse_calls, render_chat   # noqa: E402


def test_all_sources_compile():
    assert compileall.compile_dir(os.path.join(ROOT, "lifemate"), quiet=1, force=True)
    assert compileall.compile_file(os.path.join(ROOT, "docker", "predict.py"), quiet=1, force=True)


def test_dual_text_format():
    assert prompt.dual_text("mở đèn", "mở đèn phòng khách") == "[Nhận dạng 1 – PhoWhisper] mở đèn\n[Nhận dạng 2 – Gipformer] mở đèn phòng khách"


def test_enable_dual_is_idempotent():
    prompt.enable_dual(); once = prompt.SYSTEM_RULES
    prompt.enable_dual(); assert prompt.SYSTEM_RULES == once and prompt.DUAL_RULE in once


def test_parse_json_tool_call():
    out = parse_calls('<tool_call>{"name": "banking.get_balance", "arguments": {}}</tool_call>', {})
    assert out == [{"name": "banking.get_balance", "arguments": {}}]


def test_parse_function_style_tool_call_coerces_types():
    cat = {"calendar.create_event": {"parameters": {"properties": {"title": {"type": "string"}, "duration_min": {"type": "integer"}}}}}
    txt = "<tool_call><function=calendar.create_event>\n<parameter=title>\nHọp nhóm\n</parameter>\n<parameter=duration_min>\n30\n</parameter>\n</function></tool_call>"
    assert parse_calls(txt, cat) == [{"name": "calendar.create_event", "arguments": {"title": "Họp nhóm", "duration_min": 30}}]


def test_parse_multiple_and_malformed_calls():
    txt = '<tool_call>{"name": "a.x", "arguments": {"k": 1}}</tool_call>\n<tool_call>{"name": "b.y", "arguments": </tool_call>'
    out = parse_calls(txt, {})
    assert out[0] == {"name": "a.x", "arguments": {"k": 1}} and out[1]["name"] == "__bad__"


def test_render_chat_uses_qwen_template():
    s = render_chat([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])
    assert s == "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"


def test_guards_enabled_like_production():
    # production import order: infer -> agent_batch (guard flags set) -> runtime_guards
    os.environ.setdefault("GUARD_XREF", "1"); os.environ.setdefault("GUARD_BAL", "1")
    import agent_batch, runtime_guards
    assert agent_batch.Episode.__name__ == "GuardedEpisode"
    assert runtime_guards.balance_ok({"ok": True, "balance": 10}) is True
    assert runtime_guards.balance_ok({"ok": False}) is False and runtime_guards.balance_ok("x") is False


def test_soup_recipe_is_uniform():
    r = json.load(open(os.path.join(ROOT, "configs", "soup_m1.json")))
    assert len(r["loras"]) == 10 and abs(sum(r["weights"]) - 1.0) < 1e-9 and len(set(r["weights"])) == 1
