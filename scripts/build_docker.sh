#!/usr/bin/env bash
# Assemble the build context (models + code) and build/save the submission image.
# Usage: scripts/build_docker.sh <saved_models_dir with asr/ gipformer/ llm/> [image=zac2026-phamhungtien:v1]
set -euo pipefail
MODELS=$(readlink -f "$1"); IMG=${2:-zac2026-phamhungtien:v1}
ROOT=$(cd "$(dirname "$0")/.." && pwd); CTX=$ROOT/docker/ctx
rm -rf "$CTX"; mkdir -p "$CTX/models" "$CTX/code" "$CTX/req"
cp -r "$MODELS/asr" "$MODELS/gipformer" "$MODELS/llm" "$CTX/models/"
cp "$ROOT/docker/requirements.txt" "$ROOT/docker/constraints.txt" "$CTX/req/"
cp "$ROOT/docker/"{predict.py,predict.sh,start_jupyter.sh,predict_notebook.ipynb,requirements.txt} "$CTX/code/"
cp "$ROOT/docker/README_image.md" "$CTX/code/README.md"   # (the competition image also ships training_code/ with the SFT data, which is not redistributable)
rsync -a --exclude __pycache__ "$ROOT/lifemate/" "$CTX/code/lifemate/"
(cd "$CTX/code" && sha256sum lifemate/*.py predict.py predict.sh > SHA256SUMS_CODE.txt)
cp "$ROOT/docker/Dockerfile" "$CTX/Dockerfile"
docker build --platform linux/amd64 -t "$IMG" "$CTX"
OUT=$ROOT/docker/zac2026_PhamHungTien.tar.gz
docker save "$IMG" | gzip -1 > "$OUT" && md5sum "$OUT"
