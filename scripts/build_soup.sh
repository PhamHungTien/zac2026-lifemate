#!/usr/bin/env bash
# Uniform weight average of LoRA members merged into Qwen3.5-4B (bf16): W = W0 + sum_i (1/N)(alpha_i/r_i) B_i A_i
# Usage: scripts/build_soup.sh <out_dir> <lora_dir_1> [<lora_dir_2> ...]
set -euo pipefail
OUT=$(readlink -m "$1"); shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LORAS=(); for d in "$@"; do LORAS+=("$(readlink -f "$d")"); done
CUDA_VISIBLE_DEVICES= python "$ROOT/lifemate/soup_lora_lowmem.py" --base Qwen/Qwen3.5-4B --loras "${LORAS[@]}" --out "$OUT"
sha256sum "$OUT/model.safetensors"
