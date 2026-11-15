#!/usr/bin/env bash
# Run the inference pipeline without Docker, with the same environment variables as the image.
# Usage: scripts/run_local.sh <data_dir (parent of <split>/ or the split dir)> <saved_models_dir with asr/ gipformer/ llm/> [GPU=0]
set -euo pipefail
DATA=$(readlink -f "$1"); MODELS=$(readlink -f "$2"); GPU=${3:-0}
ROOT=$(cd "$(dirname "$0")/.." && pwd); OUT=$ROOT/result; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
       VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false \
       CUDA_VISIBLE_DEVICES=$GPU
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
cp "$ROOT/docker/predict.py" "$WORK/"; ln -s "$ROOT/lifemate" "$WORK/lifemate"; ln -s "$MODELS" "$WORK/saved_models"
python -u "$WORK/predict.py" --data "$DATA" --out "$OUT/submission.jsonl"
echo "wrote $OUT/submission.jsonl ($(grep -c . "$OUT/submission.jsonl") lines)"
