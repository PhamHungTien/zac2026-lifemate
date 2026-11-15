# ZAC2026 LifeMate — Đội PHẠM HÙNG TIẾN. Đóng gói theo "Hướng dẫn dùng docker để nộp bài" của BTC:
# base nvidia/cuda:13.2.0-devel-ubuntu22.04 (CUDA 13.2); code + model trong /code; BTC chạy `bash /code/predict.sh` (không mạng, không tải gì lúc chạy).
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04 AS env
ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Ho_Chi_Minh
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common gpg-agent ca-certificates curl tzdata \
 && add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-dev python3.12-venv libgl1-mesa-glx libglib2.0-0 vim ffmpeg \
 && ln -fs /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
 && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH VIRTUAL_ENV=/opt/venv
RUN --mount=type=bind,source=req,target=/tmp/req \
    pip install --no-cache-dir uv==0.13.1 \
 && uv pip install --no-cache --python /opt/venv/bin/python --index-strategy unsafe-best-match -r /tmp/req/requirements.txt -c /tmp/req/constraints.txt \
 && uv pip uninstall --python /opt/venv/bin/python torchcodec \
 && (uv pip check --python /opt/venv/bin/python || true) && pip uninstall -y uv && python -c "import torch, vllm, transformers, sherpa_onnx, librosa, soundfile; print('ENV_OK', torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__)"

FROM env AS final
# torch/vLLM dùng thư viện CUDA đi kèm gói pip (CUDA 13.0) — đúng như môi trường đã huấn luyện/đánh giá; bộ CUDA 13.2 của base vẫn đủ (nvcc, header, thư viện).
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONHASHSEED=0 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
WORKDIR /code
COPY models/asr/ /code/saved_models/asr/
COPY models/gipformer/ /code/saved_models/gipformer/
COPY models/llm/ /code/saved_models/llm/
COPY code/ /code/
RUN chmod +x /code/predict.sh /code/start_jupyter.sh
CMD ["/bin/bash", "/code/predict.sh"]
