# ZAC2026 LifeMate — Đội PHẠM HÙNG TIẾN

Agent tiếng Việt: audio yêu cầu (+ lịch sử) → **hai hệ ASR** → **LLM gọi tool** qua `zaic_tools.ToolEnv` (đúng một ToolEnv/mẫu) → `tool_calls` + `state_hash`.

## Chạy
- Suy luận: `bash /code/predict.sh` — đọc `/data/<split>/` (vd `/data/private_test/`), ghi `/result/submission.jsonl` (`id, tool_calls, state_hash, time` ms/mẫu), in thời gian nạp model và thời gian dự đoán. Mọi tham số mặc định nằm trong `predict.py`.
- Đo thời gian: `bash /code/start_jupyter.sh` (port 9777, mật khẩu `zac2026`), mở `predict_notebook.ipynb` → Run All → `/result/jupyter_submission.jsonl` (cùng pipeline `lifemate/infer.py: Pipeline`, cùng tham số với `predict.py`).
- Offline hoàn toàn; `zaic_tools` import từ thư mục split trong `/data`; không đọc `*_environment/`; không ghi gì vào `/data`. Lúc suy luận chỉ dùng `ToolEnv.validate`, `call`, `get_tool_calls`, `get_state_hash`.
- **Tất định:** seed cố định (0), giải mã greedy, vLLM `enforce_eager=True` (không biên dịch/autotune kernel), `PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

## Môi trường (image)
- Base **`nvidia/cuda:13.2.0-devel-ubuntu22.04`** (CUDA 13.2, đúng ví dụ trong hướng dẫn của BTC), Python 3.12 (venv `/opt/venv`).
- `torch 2.13.0` (CUDA 13.0), `vllm 0.32.0`, `transformers 5.19.0`, `sherpa-onnx 2.0.1`, `librosa 0.11.0`, `soundfile 0.13.1`, `jupyterlab 4.6.6`; bộ kernel FlashInfer dựng sẵn (`flashinfer-cubin`, `flashinfer-jit-cache` 0.7.0.post1) như image chính thức của vLLM. Gói cấp cao: `requirements.txt`; khi dựng image, phiên bản mọi gói phụ thuộc được ghim trùng môi trường đã dùng để huấn luyện/đánh giá, và torch dùng thư viện CUDA đi kèm gói pip như môi trường đó.

## Mô hình (tổng ≈ 5,62 tỷ tham số < 6B; LLM 4B < 5B)
| Thành phần | Model | Tham số | Ghi chú |
|---|---|---|---|
| ASR 1 (GPU) | `vinai/PhoWhisper-large` fine-tune 5 epoch trên audio TRAIN, fp16, beam 5 | ~1,55B | `saved_models/asr` |
| ASR 2 (CPU) | Gipformer 1.5 (`g-group-ai-lab/gipformer1.5-68M-rnnt`, MIT) **fine-tune 4 epoch trên audio TRAIN** (icefall, export ONNX fp32), sherpa-onnx, modified beam search 4 đường | 68,6M | `saved_models/gipformer` (encoder sha256 906b5a040f1eafcf…) |
| LLM (GPU, vLLM) | `Qwen/Qwen3.5-4B` + trung bình trọng số **10 LoRA SFT** (model soup: 8 LoRA r64 + 2 LoRA r16), gộp bf16 (sha256 411f43c8edbd074714b07ea4cab671e05cf27ff8d5bed3a198a9f35780e653ae) | 4B | context ≤ **16.384** token; `saved_models/llm` (công thức gộp: `merge_recipe.json`) |

## Vòng agent
- Prompt hệ thống liệt kê tool của app đã cài (schema từ `<split>_tools_catalog.json` của chính split đang chạy), ngữ cảnh, lịch sử; lời người dùng gồm hai bản nhận dạng (PhoWhisper | Gipformer).
- Mỗi bước: LLM sinh `<tool_call>{name, arguments}</tool_call>` (greedy, seed 0) → kiểm schema (`validate`) → `call` → kết quả đưa lại hội thoại; dừng khi model trả lời văn bản. Thiếu thông tin → `sys.ask_missing_info`; không app phù hợp → không gọi tool.
- **Chốt chặn tất định** (`lifemate/runtime_guards.py` v4.3c — mọi luật rút ra CHỈ từ tập TRAIN): ID trong tham số `x-ref` phải xuất hiện trong kết quả tra cứu hoặc lịch sử; không lặp lại thao tác ghi đã hoàn tất trong lịch sử; chuyển tiền/đổi điểm không vượt số dư/điểm đã thấy; bảng tổng hoá đơn/số dư; ghi chú giá vàng mua/bán; gợi ý thử lại khi tìm có lọc trả rỗng. Không có luật riêng cho app nào chỉ có ở public.
- An toàn thời gian (≤ 30 s/mẫu): ngưỡng 25 s/mẫu cho vòng agent; **khởi động trước lúc nạp model** (`Pipeline._warmup`: hai lượt sinh giả rồi xoá prefix cache) để mẫu đầu không bị chậm vì biên dịch kernel lần đầu trên GPU mới — đo trên RTX 5090 (driver 595.91, cache trống): mẫu đầu 55,9 s → 1,9 s, kết quả không đổi. Thời gian/mẫu trên RTX 5090: trung bình 2,95 s, max 5,1 s (20 mẫu TRAIN); trên public 634 mẫu (GPU 48 GB giới hạn 32 GB): trung bình 3,95 s, p95 6,9 s, max 10,2 s.
- An toàn bộ nhớ (máy 24 GB, vd A30 ghi ở trang Rule): vLLM giữ 60% bộ nhớ GPU; PhoWhisper chạy theo lô ≤ 4 câu × 5 beam, hết bộ nhớ thì tự chạy lại từng câu — bước chạy lại nằm NGOÀI khối `except` để bộ nhớ của lô lỗi được trả trước (FAQ PyTorch). **Lưới an toàn từng mẫu** (`Pipeline.predict`): lỗi bất thường ở một mẫu → huỷ yêu cầu vLLM còn dở, dọn bộ nhớ, chạy lại mẫu đó một lần với ToolEnv mới; vẫn lỗi → ghi dòng không gọi tool (state_hash của môi trường ban đầu) để cả lượt chạy không dừng. Không lỗi thì kết quả giữ nguyên.

## Dữ liệu và huấn luyện (chi tiết, lệnh, checksum: `training_code/README.md`)
- **Không dùng bất kỳ dữ liệu nào của public_test/private_test** để huấn luyện, sinh dữ liệu, chọn luật hay chỉnh tham số (không câu, audio, ngữ cảnh, environment, **không catalog và không bộ mô phỏng zaic_tools của public**) — theo FAQ BTC 09/11/2026. Điểm public chỉ được đọc từ bảng xếp hạng.
- Nguồn dữ liệu: (1) **TRAIN chính thức** 1.545 mẫu (audio, nhãn, environment qua ToolEnv); (2) **app mới tự thiết kế (syn2)**: LLM thiết kế 56 app hư cấu (schema + code mô phỏng) CHỈ từ các app của TRAIN, hội thoại sinh trên ngữ cảnh mẫu TRAIN ngoài tập dev, mọi chuỗi call được thực thi và kiểm chứng trong ToolEnv; loại mọi app trùng tên app của public; (3) biến thể yêu cầu trên trạng thái app của TRAIN (syn_norm).
- Teacher sinh dữ liệu (chỉ văn bản, chỉ khi phát triển, không dùng lúc suy luận): DeepSeek V4 Pro, Meta Muse Spark 1.3, GPT-5.5 (qua API), **Qwen/Qwen3.6-27B-FP8 (Apache-2.0, tự host)**; Qwen3-4B-Instruct (diễn đạt lại).
- LLM: nhiều LoRA SFT (r64/α128 và r16/α32), 1 epoch, các seed/công thức dữ liệu khác nhau → trung bình trọng số (soup). ASR 2: Gipformer 1.5 fine-tune trên audio TRAIN (nhãn `audio_text` của BTC, chuẩn hoá chữ hoa/số → chữ đọc), chọn số epoch trên dev nội bộ rồi train lại trên toàn bộ TRAIN. Seed cố định ở train và infer. Base model (Qwen3.5-4B, PhoWhisper-large, Gipformer 1.5) không đóng gói trong image, tải từ HuggingFace khi tái lập.

## Bản này
- LLM = **soupM1** = trung bình đều 10 LoRA: q35_v25, q35_v25s2, q35_v26, q35_v27, q35_v27b, q35_v27c, q35_v28, q35_v29 (r64) + q35_v30r16_301, q35_v32r16 (r16); ASR 2 = Gipformer-FT (`gip_ft_all`). Public 74,51. Chi tiết dữ liệu/lệnh: `training_code/README.md`; dữ liệu SFT sạch kèm md5: `training_code/data_clean/`.
