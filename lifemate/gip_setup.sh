#!/bin/bash
# venv riêng để fine-tune Gipformer: đúng bộ phiên bản trong pyproject.toml của repo gipformer (extra "pytorch"): torch 2.8.0 cu128 + k2 + kaldifeat.
set -euo pipefail
[ -x /root/gipvenv/bin/python ] || uv venv --python 3.11 /root/gipvenv
source /root/gipvenv/bin/activate
uv pip install "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
uv pip install "k2==1.24.4.dev20250807+cuda12.8.torch2.8.0" --find-links https://k2-fsa.github.io/k2/cuda.html 2>&1 | tail -2
uv pip install "kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0" --find-links https://csukuangfj.github.io/kaldifeat/cuda.html 2>&1 | tail -2
uv pip install "sentencepiece==0.2.1" kaldialign "pypinyin==0.50.0" tensorboard soundfile numpy onnx onnxruntime onnxscript 2>&1 | tail -2
python -c "import torch, k2, kaldifeat, sentencepiece, onnx; print('torch', torch.__version__, 'k2', getattr(k2, '__dev_version__', '?'), 'cuda', torch.cuda.is_available())"
echo GIP_SETUP_DONE
