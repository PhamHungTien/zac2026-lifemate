#!/bin/bash
# ZAC2026 LifeMate — Đội PHẠM HÙNG TIẾN. BTC: docker run --gpus '"device=0"' -v <data>:/data:ro -v <result>:/result <image> /bin/bash /code/predict.sh
set -uo pipefail
cd /code
mkdir -p /result || { echo "ERROR: cannot create /result" >&2; exit 2; }
DRV=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
echo "GPU/driver: ${DRV:-unknown}"
cuda_ok(){ python3 -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda(); print('CUDA OK', torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"; }
if ! cuda_ok; then
  if [ -d /usr/local/cuda/compat ]; then
    echo "CUDA init failed -> retry with forward-compat libs"; export LD_LIBRARY_PATH=/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}
    cuda_ok || { echo "ERROR: CUDA unavailable" >&2; exit 5; }
  else echo "ERROR: CUDA unavailable" >&2; exit 5; fi
fi
T0=$(date +%s)
# exit 75 = lỗi khởi tạo vLLM TRƯỚC khi xử lý bất kỳ mẫu nào (chưa tạo ToolEnv) -> thử lại 1 lần
for attempt in 1 2; do
  python3 /code/predict.py && break
  status=$?
  if [ "$status" -ne 75 ] || [ "$attempt" -eq 2 ]; then echo "predict.py failed (exit $status)" >&2; exit "$status"; fi
  echo "vLLM startup failed before any sample; retry in 20 s" >&2; sleep 20
done
N_OUT=$(grep -c . /result/submission.jsonl)
echo "output will be saved in /result/submission.jsonl ($N_OUT lines, total $(( $(date +%s) - T0 )) s)"
