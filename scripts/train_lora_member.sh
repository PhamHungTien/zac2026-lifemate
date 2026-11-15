#!/usr/bin/env bash
# Train one LoRA SFT member of the soup (recipe used for all members: 1 epoch, lr 2e-4, accum 8, pad 1024).
# Usage: scripts/train_lora_member.sh <name> <data.jsonl> <seed> [rank=64] [alpha=128]
set -euo pipefail
NAME=$1; DATA=$(readlink -f "$2"); SEED=$3; R=${4:-64}; A=${5:-128}
ROOT=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$ROOT/ckpt"
cd "$ROOT/lifemate"
python -u train_hf.py --model Qwen/Qwen3.5-4B --data "$DATA" --out "$ROOT/ckpt/$NAME" --epochs 1 --lr 2e-4 \
    --lora "$R" --alpha "$A" --single --accum 8 --pad_to 1024 --seed "$SEED" --save_every 100
sha256sum "$ROOT/ckpt/$NAME/adapter_model.safetensors"
