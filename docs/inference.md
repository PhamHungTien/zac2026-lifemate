# Inference

## Docker (as used by the organizers)

The image is built from `docker/Dockerfile`: base `nvidia/cuda:13.2.0-devel-ubuntu22.04`, Python 3.12 in `/opt/venv`, dependencies pinned by
`docker/requirements.txt` + `docker/constraints.txt` (torch 2.13.0 with CUDA 13.0 libraries from pip, vLLM 0.32.0, transformers 5.19.0,
sherpa-onnx 2.0.1, prebuilt FlashInfer kernels). Code and models live in `/code`:

```
/code/predict.sh  predict.py  predict_notebook.ipynb  start_jupyter.sh  requirements.txt  README.md  lifemate/
/code/saved_models/{asr,gipformer,llm}/
/code/training_code/
```

```bash
docker run --gpus '"device=0"' --network none -v /path/to/data:/data:ro -v $PWD/result:/result \
    zac2026-phamhungtien:v1 /bin/bash /code/predict.sh
```

- `/data` may be the parent of the split folder (`/data/private_test/private_test.jsonl`, …) or the split folder itself; the split is detected
  from `<split>/<split>_tools_catalog.json`. `zaic_tools` is imported from the split folder, never from the image. Nothing is written to `/data`.
- Output: `/result/submission.jsonl` with `{"id", "tool_calls", "state_hash", "time"}` per sample (`time` in ms, measured from before the
  audio is read until the episode ends), plus `/result/timing.jsonl`. Model loading time and prediction time are printed to stdout.
- All hyper-parameters are defaults in `predict.py`: ASR beam 5, Gipformer 4 threads, `gpu_memory_utilization=0.60`, `max_model_len=16384`,
  `max_num_seqs=16`, time budget 25 s per sample, guards `GUARD_XREF=1 GUARD_BAL=1 HINT_BILL=1 HINT_GOLD=1`.

## Timing notebook

```bash
docker run -it --gpus '"device=0"' -p 9777:9777 -v /path/to/data:/data:ro -v $PWD/result:/result \
    zac2026-phamhungtien:v1 /bin/bash /code/start_jupyter.sh      # password: zac2026
```

`predict_notebook.ipynb` → *Run All*: (1) fixed seed, (2) load models, (3) read test cases, (4) predict sample by sample →
`/result/jupyter_submission.jsonl`, same format and same predictions as `submission.jsonl`.

## Without Docker

```bash
bash scripts/run_local.sh /path/to/data /path/to/saved_models [GPU]
```

The script sets the same environment variables as the image and writes `result/submission.jsonl`.

## Speed and cold start

On a fresh RTX 5090 the first real generation compiles kernels (≈ 54 s with empty caches), which would push the first sample above the
30 s/sample limit. `Pipeline._warmup()` therefore runs two short dummy generations (prefill + decode, then a prefix-cache hit) while the
models load and resets the prefix cache afterwards, so predictions are unchanged. Measured on RTX 5090 (driver 595.91, empty caches):
first sample 55.9 s → 1.9 s; mean 2.95 s per sample, max 5.1 s; model loading ≈ 136 s including the warm-up. On the public test (634 samples,
48 GB GPU capped at 32 GB): mean 3.95 s, p95 6.9 s, max 10.2 s.

### Memory safety on 24 GB GPUs

The rules page lists an NVIDIA A30 (24 GB) as the grading GPU, while the Docker guide lists an RTX 5090 (32 GB); the image is built to run
on both. vLLM takes 60 % of GPU memory, and PhoWhisper decodes at most 4 utterances × 5 beams per batch (about 5 GB of cross-attention
cache), which leaves little headroom on a 24 GB card. On a CUDA out-of-memory error the batch is retried one utterance at a time *outside*
the `except` block, after the failed batch's tensors have been released (retrying inside `except` keeps them alive through the traceback).
`Pipeline.predict` adds a per-sample safety net: an unexpected error aborts any unfinished vLLM request, frees memory and re-runs the sample
once with a fresh `ToolEnv`; if it fails again, the sample is written with no tool calls (initial state hash), so the run never stops.
Without errors the output is unchanged.
