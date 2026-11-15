<div align="center">

# LifeMate — trợ lý giọng nói tiếng Việt biến lời nói thành hành động

**Zalo AI Challenge 2026 · LifeMate: Agentic AI That Turns Your Voice Into Action (bảng SLM)**
Đội **PHẠM HÙNG TIẾN**

[English](README.md) · [Kiến trúc](docs/architecture.md) · [Dữ liệu](docs/data.md) · [Huấn luyện](docs/training.md) · [Suy luận](docs/inference.md) · [Kết quả](docs/results.md)

</div>

Người dùng nói một yêu cầu bằng tiếng Việt ("chuyển cho mẹ hai triệu từ tài khoản tiết kiệm", "đặt lịch họp với Minh chiều mai"…). Hệ thống phải
hiểu audio (cùng lịch sử hội thoại và ngữ cảnh thiết bị), gọi đúng tool của các app đã cài qua `zaic_tools.ToolEnv` của BTC, và để lại trạng thái
app giống hệt lời giải chuẩn. Điểm mỗi mẫu = *state hash đúng* × *F1 của các lời gọi tool*.

## Điểm chính

- **Hai bản nhận dạng bổ sung nhau.** **PhoWhisper-large** fine-tune (GPU) và **Gipformer 1.5** RNN-T fine-tune (CPU, sherpa-onnx) cùng nhận dạng mọi
  lượt nói; LLM thấy cả hai bản và tự gỡ chỗ khác nhau bằng ngữ cảnh và kết quả tool.
- **LLM nhỏ, model soup.** **Qwen3.5-4B** + trung bình trọng số đều của **10 LoRA SFT** (8 × r64 + 2 × r16, khác công thức dữ liệu và seed), gộp
  thành một checkpoint bf16, chạy bằng **vLLM** (greedy, chế độ eager, seed 0) — tổng ≈ 5,6 tỷ tham số.
- **Agent gọi tool với chốt chặn tất định.** Kiểm schema trước mọi lời gọi, kiểm nguồn gốc ID, không lặp thao tác ghi, giới hạn số dư, bảng tính sẵn —
  mọi luật rút ra chỉ từ tập TRAIN.
- **Dữ liệu sạch.** Chỉ tập TRAIN chính thức + dữ liệu tổng hợp tự tạo (app hư cấu thiết kế từ app của TRAIN, mọi chuỗi lời gọi được thực thi và
  kiểm chứng trong `ToolEnv`). Không dùng dữ liệu public/private test để huấn luyện, sinh dữ liệu, thiết kế luật hay chỉnh tham số.
- **Tái lập, offline, tất định.** Một Docker image (`nvidia/cuda:13.2.0-devel-ubuntu22.04`), không cần mạng khi suy luận, chạy lại cho kết quả giống
  từng byte; phụ thuộc được ghim phiên bản; notebook Jupyter tái hiện đúng `predict.py`.

## Kết quả

| Cấu hình (pipeline suy luận như nhau) | Public LB |
|---|---|
| Soup 8 LoRA + Gipformer 1.5 (gốc) | 73,34 |
| Soup 8 LoRA + Gipformer 1.5 **fine-tune** | 73,70 |
| **Soup 10 LoRA (+2 × r16) + Gipformer fine-tune — bản nộp cuối** | **74,51** |

WER trên tập dev nội bộ (452 mẫu, văn bản chuẩn hoá): Gipformer 1.5 16,03 → **8,79** sau fine-tune; PhoWhisper-large fine-tune 10,68.
Chi tiết thí nghiệm (kể cả hướng *không* hiệu quả): [docs/results.md](docs/results.md).

## Chạy nhanh

```bash
docker load -i zac2026_PhamHungTien.tar.gz            # -> zac2026-phamhungtien:v1
docker run --gpus '"device=0"' --network none \
  -v /duong/dan/data:/data:ro -v $PWD/result:/result \
  zac2026-phamhungtien:v1 /bin/bash /code/predict.sh    # /data/<split>/... -> /result/submission.jsonl
bash scripts/build_docker.sh /duong/dan/saved_models   # tự dựng image từ 3 thư mục model (asr/, gipformer/, llm/)
bash scripts/run_local.sh /duong/dan/data /duong/dan/saved_models   # chạy không cần Docker
```

Cấu trúc thư mục, phần cứng, dữ liệu và giấy phép: xem [README.md](README.md). Quy trình huấn luyện từng bước: [docs/training.md](docs/training.md).
