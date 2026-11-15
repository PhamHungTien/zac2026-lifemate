<div align="center">

# LifeMate — a Vietnamese voice agent that turns speech into tool calls

**Zalo AI Challenge 2026 · LifeMate: Agentic AI That Turns Your Voice Into Action (SLM track)**
Team **PHẠM HÙNG TIẾN**

[Tiếng Việt](README.vi.md) · [Architecture](docs/architecture.md) · [Data](docs/data.md) · [Training](docs/training.md) · [Inference](docs/inference.md) · [Results](docs/results.md)

![python](https://img.shields.io/badge/python-3.12-blue) ![cuda](https://img.shields.io/badge/CUDA-13.2-76b900) ![vllm](https://img.shields.io/badge/vLLM-0.32.0-orange) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

</div>

A user speaks a request in Vietnamese ("chuyển cho mẹ hai triệu từ tài khoản tiết kiệm", "đặt lịch họp với Minh chiều mai"…). The system must
understand the audio (plus the conversation history and device context), call the right tools of the installed apps through the organizer's
`zaic_tools.ToolEnv`, and leave the app state exactly as the gold solution does. Score per sample = *state hash correct* × *F1 of the tool calls*.

## Highlights

- **Two complementary ASR views.** A fine-tuned **PhoWhisper-large** (GPU) and a fine-tuned **Gipformer 1.5** RNN-T (CPU, sherpa-onnx) both
  transcribe every user turn; the LLM sees both hypotheses and resolves disagreements from context and tool results.
- **Small LLM, model soup.** **Qwen3.5-4B** + the uniform weight average of **10 LoRA SFT adapters** (8 × r64 + 2 × r16, different data mixes and
  seeds), merged into one bf16 checkpoint and served with **vLLM** (greedy, eager mode, seed 0) — total ≈ 5.6 B parameters.
- **Tool-calling agent with deterministic guards.** Schema validation before every call, ID-provenance checks, no repeated write operations, balance
  limits and pre-computed summaries — rules derived from the training split only.
- **Clean data.** Only the official TRAIN split plus our own synthetic data (fictional apps designed from TRAIN apps, verified by executing every
  call chain in `ToolEnv`). No public/private test data is used for training, generation, rule design or tuning.
- **Reproducible, offline, deterministic.** One Docker image (`nvidia/cuda:13.2.0-devel-ubuntu22.04`), no network at inference, byte-identical
  outputs across reruns; pinned dependencies and a Jupyter notebook that reproduces `predict.py` exactly.

## Pipeline

```mermaid
flowchart LR
    A[Audio turns<br/>+ history + context] --> B[PhoWhisper-large FT<br/>GPU · beam 5]
    A --> C[Gipformer 1.5 FT<br/>CPU · sherpa-onnx]
    B --> D[Dual-view prompt<br/>tool schemas · context · history]
    C --> D
    D --> E[Qwen3.5-4B soup of 10 LoRA<br/>vLLM · greedy]
    E -->|tool_call| F[Guards + schema validation]
    F -->|call| G[zaic_tools.ToolEnv]
    G -->|result| E
    E -->|final answer| H[tool_calls + state_hash]
```

## Results

| Configuration (inference pipeline identical) | Public LB |
|---|---|
| 8-LoRA soup + Gipformer 1.5 (base) | 73.34 |
| 8-LoRA soup + Gipformer 1.5 **fine-tuned** | 73.70 |
| **10-LoRA soup (+2 × r16) + Gipformer fine-tuned — final** | **74.51** |

ASR word error rate on our internal dev split (452 samples, normalized text): Gipformer 1.5 16.03 → **8.79** after in-domain fine-tuning;
PhoWhisper-large fine-tuned 10.68. More ablations (including what did *not* help) in [docs/results.md](docs/results.md).

## Repository layout

```
├── docker/          Dockerfile (CUDA 13.2), predict.py / predict.sh, predict_notebook.ipynb, start_jupyter.sh, pinned requirements
├── lifemate/        all source code
│   ├── infer.py, agent.py, agent_batch.py, prompt.py, runtime_guards.py, common.py   ← inference pipeline + agent loop + guards
│   ├── asr_train.py, asr.py, asr_tta.py, gip_ft.py, gip_beam.py, vi_norm.py           ← ASR fine-tuning and decoding
│   ├── build_sft.py, build_v26.py, rename.py, syn_gen.py, syn_norm.py,
│   │   newapp_gen.py, newapp_samples_clean.py, llm_api.py, llm_local.py, distill/     ← SFT data + synthetic data generation
│   ├── para/, noise/                                                                   ← paraphrase + simulated-ASR-noise augmentation
│   └── train_hf.py, soup_lora_lowmem.py, merge_lora.py, run_vllm.py, rl/              ← LoRA training, model soup, evaluation
├── configs/         soup recipe (members, weights, adapter hashes), data splits (sample IDs only)
├── scripts/         end-to-end helper scripts (ASR fine-tuning, LoRA members, soup, Docker build, local inference)
├── docs/            architecture, data, training, inference, results
└── tests/           unit tests for the agent core (run in CI, no GPU needed)
```

## Quick start

**Run the released image** exactly as the organizers do (GPU, no network):

```bash
docker load -i zac2026_PhamHungTien.tar.gz           # -> zac2026-phamhungtien:v1
docker run --gpus '"device=0"' --network none \
  -v /path/to/data:/data:ro -v $PWD/result:/result \
  zac2026-phamhungtien:v1 /bin/bash /code/predict.sh   # /data/<split>/... -> /result/submission.jsonl
```

**Build it yourself** from the three model folders (`asr/`, `gipformer/`, `llm/`):

```bash
bash scripts/build_docker.sh /path/to/saved_models    # docker/ctx -> image zac2026-phamhungtien:v1 (+ .tar.gz and md5)
```

**Run without Docker** (Python 3.12 environment from `docker/requirements.txt`):

```bash
bash scripts/run_local.sh /path/to/data /path/to/saved_models   # writes result/submission.jsonl
```

Training from scratch (ASR fine-tuning, synthetic data, 10 LoRA members, soup) is documented step by step in [docs/training.md](docs/training.md).

## Hardware

Training: 2 × NVIDIA RTX 5880 Ada (48 GB). Inference target: 1 × RTX 5090 (32 GB), 16 CPU cores; ≈ 3 s per sample on average on an
RTX 5090 (audio decoding + both ASR models + all agent steps, max ≈ 5 s on our checks), well under the 30 s/sample limit; model loading
including a kernel warm-up ≈ 2 min.

## Data and models

The competition data is owned by the organizers and is **not** redistributed here; place it under `train+public_test/` (see
[docs/data.md](docs/data.md)). Base models are downloaded from Hugging Face: `vinai/PhoWhisper-large`, `g-group-ai-lab/gipformer1.5-68M-rnnt`,
`Qwen/Qwen3.5-4B`. Fine-tuned weights are distributed only inside the competition submission image.

## Acknowledgements

PhoWhisper (VinAI Research), Gipformer (G-Group AI Lab), Qwen3.5 (Qwen team), vLLM, k2-fsa icefall and sherpa-onnx, and the Zalo AI Challenge
2026 organizers.

## License

Code: [MIT](LICENSE). Model weights follow the licenses of their base models.
