# Architecture

## Task recap

Each test case contains the final user request as audio, the earlier turns of the conversation (user turns as audio, assistant turns as text),
the device context (installed apps, current time) and a per-sample app state that is only reachable through `zaic_tools.ToolEnv`. The system must
issue tool calls that leave the environment in the gold state. Score = `state_hash` correct × F1 over tool calls (exact name + arguments).

## Components

| Stage | Model / module | Where it runs | Notes |
|---|---|---|---|
| ASR view 1 | `vinai/PhoWhisper-large`, fine-tuned 5 epochs on TRAIN audio | GPU, fp16, beam 5 | `lifemate/infer.py: ASR` |
| ASR view 2 | Gipformer 1.5 (68.6 M, RNN-T), fine-tuned 4 epochs on TRAIN audio, exported to ONNX | CPU, sherpa-onnx, modified beam search (4 paths) | `lifemate/infer.py: Gipformer` |
| Prompt | tool schemas of the installed apps, context, history, both transcripts | — | `lifemate/prompt.py` |
| Policy | Qwen3.5-4B + uniform average of 10 LoRA SFT adapters, merged bf16 | GPU, vLLM 0.32, greedy, `enforce_eager=True` | `configs/soup_m1.json` |
| Agent loop | parse `<tool_call>` → validate → call → feed result → repeat | — | `lifemate/agent_batch.py` |
| Guards | deterministic checks and hints on top of the policy | — | `lifemate/runtime_guards.py` (v4.3c) |

## Dual-view prompt

Every user utterance is rendered as

```
[Nhận dạng 1 – PhoWhisper] <transcript 1>
[Nhận dạng 2 – Gipformer] <transcript 2>
```

and the system prompt states that both lines are automatic transcripts that may contain recognition errors. The two recognizers (an
attention encoder-decoder and a transducer) make different errors, so the LLM can often recover names, amounts and negations that a single
transcript would lose. The same format is used for SFT data (with real out-of-fold transcripts) and at inference.

## Agent loop

1. Build the chat: system rules + tool list (only tools of installed apps, compact schema rendering) + context + history + the request.
2. Generate until `<|im_end|>` (greedy, ≤ 768 new tokens per step).
3. Parse every `<tool_call>{"name": …, "arguments": …}</tool_call>`; validate it against the schema (`ToolEnv.validate`); execute valid calls with
   `ToolEnv.call` and append the results to the conversation.
4. Stop when the model answers with text and no call, or when the per-sample time budget (25 s) is reached.
5. Missing mandatory information → `sys.ask_missing_info`; nothing applicable → no tool call.

Exactly one `ToolEnv` is created per sample; the timer starts before reading any audio. Before the first sample, `Pipeline._warmup()` runs two
dummy generations during model loading so that one-time kernel compilation on a new GPU never lands inside a timed sample.

## Deterministic guards (v4.3c)

All rules were written from patterns in the TRAIN split; none is specific to an app that only appears in the public test.

- **ID provenance** — an argument declared as a cross-reference (`x-ref`) must have appeared in an earlier tool result or in the history.
- **No repeated writes** — a one-shot write already completed in the history is not executed again.
- **Balance limits** — transfers / point redemptions above the balance observed in tool results are blocked.
- **Computed hints** — after reading unpaid bills and the account balance, a pre-computed table (totals vs. balance, earliest due date) is appended
  to the tool result; gold prices get a buy/sell annotation; an empty filtered search gets a retry hint.

Hints only add text to tool results; they never rewrite the model's calls.

## Determinism

Seed 0 everywhere, greedy decoding, vLLM in eager mode (no CUDA graphs, no autotuning), in-process engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`),
`PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Two consecutive runs of the image produce byte-identical `submission.jsonl` files, and the
notebook uses the same `Pipeline` class and defaults as `predict.py`, so `jupyter_submission.jsonl` matches `submission.jsonl`.
