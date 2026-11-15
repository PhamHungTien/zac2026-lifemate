"""ZAC2026 LifeMate — Đội PHẠM HÙNG TIẾN. Suy luận: /data/<split>/ -> /result/submission.jsonl ({id, tool_calls, state_hash, time(ms)}).
Mọi hyperparameter là mặc định ở đây (BTC chỉ chạy `bash /code/predict.sh`). Chạy offline, greedy, seed cố định, một ToolEnv/mẫu,
zaic_tools lấy từ chính thư mục split trong /data (không dùng bản đóng trong image)."""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # sampler thuần PyTorch: tất định, không JIT flashinfer
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # engine trong cùng tiến trình: giống hệt giữa predict.py và notebook
# Chốt chặn tất định lúc chạy (lifemate/runtime_guards.py): ID tham số x-ref phải đã xuất hiện trong kết quả tra cứu cùng app/lịch sử;
# không lặp lệnh một-lần đã xong trong lịch sử; không chuyển tiền/trừ kho vượt số dư/tồn kho đã quan sát. Chỉ dùng catalog + history + kết quả tool của mẫu.
os.environ.setdefault("GUARD_XREF", "1"); os.environ.setdefault("GUARD_BAL", "1")
# Gợi ý tính toán từ kết quả tool đã quan sát: bảng hoá đơn chưa đóng + số dư (tổng các khoản so với số dư, hạn sớm nhất) khi đã gọi cả
# bill_payment.list_bills và banking.get_balance. Không đổi lệnh của model, chỉ thêm dòng tính sẵn vào kết quả tool.
# v4.3b: thêm gợi ý tìm lại khi tìm kiếm có lọc trả rỗng, chặn trả hai hoá đơn từ tài khoản không đủ (khi người dùng nói vậy), chú thích giá vàng mua vào/bán ra.
os.environ.setdefault("HINT_BILL", "1"); os.environ.setdefault("HINT_GOLD", "1")
os.environ.setdefault("GUARD_ASKX", "0"); os.environ.setdefault("EMPTY_AS_ERR", "0")
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(CODE, "lifemate"))
import infer

DEFAULTS = dict(
    data="/data", out="/result/submission.jsonl",
    asr_model=os.path.join(CODE, "saved_models/asr"),            # PhoWhisper-large fine-tune (asr_all_e5), fp16, GPU
    llm=os.path.join(CODE, "saved_models/llm"),                  # Qwen3.5-4B + trung bình đều 10 LoRA SFT (soupM1), gộp bf16
    gip_model=os.path.join(CODE, "saved_models/gipformer"),      # Gipformer 1.5 (68,6M) fine-tune trên audio TRAIN, sherpa-onnx, CPU
    asr_beams=5, gip_threads=4, gpu_mem=0.60, max_len=16384, max_num_seqs=16, budget=25.0, allow_write_repeat=0, rescue=0.0,
)

if __name__ == "__main__":
    infer.main(defaults=DEFAULTS)
