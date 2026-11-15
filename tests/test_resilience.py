"""CPU-only tests for the out-of-memory fallback and the per-sample safety net (no model, no GPU, no torch)."""
import os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lifemate"))

import infer  # noqa: E402


class FakeOOM(RuntimeError):
    pass


FAKE_TORCH = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=FakeOOM, empty_cache=lambda: None))


def test_asr_retries_one_utterance_at_a_time_after_oom():
    asr = object.__new__(infer.ASR); asr.torch = FAKE_TORCH; calls = []

    def gen(paths):
        calls.append(len(paths))
        if len(paths) > 1:
            raise FakeOOM("CUDA out of memory (simulated)")
        return [f"t:{paths[0]}"]

    asr._gen = gen
    assert asr(list("abcdef"), bs=4) == [f"t:{x}" for x in "abcdef"]
    assert calls == [4, 1, 1, 1, 1, 2, 1, 1]


def _pipeline(predict_once, pending=("7",)):
    p = object.__new__(infer.Pipeline); p.split = "s"
    p.common = types.SimpleNamespace(tool_env=lambda split, sid: types.SimpleNamespace(get_state_hash=lambda: "H0"))
    states = {k: 1 for k in pending}; aborted = []

    def abort_request(ids, internal=False):
        assert internal
        aborted.extend(ids); states.clear()

    engine = types.SimpleNamespace(output_processor=types.SimpleNamespace(request_states=states), abort_request=abort_request)
    p.llm = types.SimpleNamespace(llm_engine=engine)
    p.asr = types.SimpleNamespace(torch=FAKE_TORCH)
    p._predict_once = predict_once
    return p, aborted


def test_safety_net_aborts_pending_requests_and_retries_once():
    n = {"k": 0}

    def once(it):
        n["k"] += 1
        if n["k"] == 1:
            raise RuntimeError("simulated failure")
        return {"id": it["id"], "tool_calls": [{"name": "x", "arguments": {}}], "state_hash": "H1", "time": 5}, {"id": it["id"], "sec": 0.005}

    p, aborted = _pipeline(once)
    line, rec = p.predict({"id": "train_x"})
    assert line["tool_calls"] and line["state_hash"] == "H1" and rec["retried"] and aborted == ["7"]


def test_safety_net_writes_a_no_call_line_after_two_errors():
    def fail(it):
        raise ValueError("simulated failure")

    p, _ = _pipeline(fail)
    line, rec = p.predict({"id": "train_y"})
    assert line["id"] == "train_y" and line["tool_calls"] == [] and line["state_hash"] == "H0" and rec["failed"]


def test_safety_net_is_transparent_without_errors():
    def ok(it):
        return {"id": it["id"], "tool_calls": [], "state_hash": "Hz", "time": 3}, {"id": it["id"], "sec": 0.003}

    p, aborted = _pipeline(ok)
    assert p.predict({"id": "z"}) == ok({"id": "z"}) and aborted == []
