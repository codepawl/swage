# swage

**Huấn luyện và fine-tune mô hình ngôn ngữ trên phần cứng phổ thông.**

swage là framework huấn luyện mã nguồn mở tập trung vào bộ nhớ thấp, tốc độ ổn định và đo đạc tái lập. Trình huấn luyện chính là `swage-cuda`, fine-tune Llama, Qwen2 và Qwen3-1.7B trên GPU NVIDIA mà không cần cài PyTorch.

[Benchmark](SWAGE-BENCH.md) | [Hướng dẫn CLI](native/LLM.md) | [Thiết bị hỗ trợ](#thiết-bị-đã-kiểm-thử) | [English](README.md)

## Kết quả nổi bật ở 8K QLoRA

Qwen2.5-7B trên một RTX 3060 12 GB, NF4-64, LoRA Q/V hạng 4, 256 bước batch 1 ở độ dài 8.192 (2.097.152 token Wikipedia tiếng Việt mỗi seed, qua bốn chặng dừng và khôi phục).

| Seed dữ liệu, LoRA | Engine | Tốc độ gộp (tok/s) | Tổng thời gian (s) | Đỉnh VRAM (GB) | Đỉnh RAM (GB) | Test loss cuối |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

Số liệu trên chạy bằng bản Windows `-Vendor` có cuDNN và stream embedding. Gói cài chuẩn dùng FlashAttention tự viết. Xem đủ bộ nhớ chia sẻ, bước chậm và giới hạn ở [SWAGE-BENCH.md](SWAGE-BENCH.md#paired-8k-qlora-across-210m-tokens).

## Bắt đầu nhanh trong 5 phút (`swage-cuda`)

Cần Python 3.11 trở lên, CUDA Toolkit (`nvcc` và cuBLAS), và Visual Studio x64 C++ tools trên Windows.

1. Cài `swage-cuda` không cần PyTorch. Bộ cài tự nhận diện kiến trúc GPU.

   ```sh
   uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
   ```

2. Chạy thử một bước NF4 để kiểm tra CUDA và xác nhận không nạp PyTorch.

   ```sh
   swage-cuda doctor
   ```

3. Xem kế hoạch bộ nhớ từ repo HuggingFace. Lệnh chỉ tải mỗi `config.json`.

   ```sh
   swage-cuda plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

4. Fine-tune đủ 7 lớp attention và MLP với `--fit` tự căn VRAM/RAM.

   ```sh
   swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 --fit
   ```

5. Chạy thử prompt ngay với adapter vừa xuất mà không cần PyTorch.

   ```sh
   swage-cuda generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

Xem [native/LLM.md](native/LLM.md) cho dừng/tiếp tục giữa epoch, cờ bộ nhớ thủ công, tải cache HuggingFace và định dạng JSONL. Xem [native/BENCHMARKS.md](native/BENCHMARKS.md) để chạy lại các bài so sánh.

### Các tính năng chính của `swage-cuda`

- QLoRA 4-bit (NF4-64) tính bằng BF16, lưu hệ số scale BF16 chính xác, không cần PyTorch khi chạy.
- Chọn lớp LoRA linh hoạt (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, preset `qv`, `attn`, `mlp`, `all`) kèm `--alpha`.
- Tự căn `--fit` cùng offload checkpoint bất đồng bộ, stream embedding và nạp trước các lớp NF4 đóng băng từ RAM.
- Tải và cache safetensors trực tiếp từ HuggingFace Hub với resume HTTP `Range` và kiểm tra SHA-256 LFS.
- Dừng và tiếp tục giữa epoch với tích lũy gradient theo số token có nhãn, giới hạn chuẩn gradient, warmup và giảm tuyến tính.
- Lệnh `generate` chạy thử nhanh greedy hoặc sampling (chưa có KV cache).

## Thiết bị đã kiểm thử

| Nền tảng | Phạm vi đã kiểm chứng |
| --- | --- |
| Windows x64 (`swage-cuda`) | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K QLoRA, Qwen2.5-14B lượt ngắn, Qwen3-1.7B parity |
| Linux x64 (`swage-cuda`) | Đã có `native/build.sh` và CI Ubuntu 24.04 cho build và test CPU. Chưa kiểm thử GPU thật |
| macOS Apple Silicon (`swage-train`) | Huấn luyện bảng trên CPU và MPS, fine-tune head, khôi phục và dự đoán trên M5 |
| Ubuntu x64 và ARM64 (`swage-train`) | Huấn luyện CPU, khôi phục checkpoint, xuất và dự đoán |

Bản alpha này dùng một GPU cho mỗi lượt huấn luyện.

## Bản PyTorch (`swage-train`)

[Gói wheel v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0) giữ lại `swage-train` cho mô hình PyTorch tùy chỉnh, phân loại bảng CSV và Apple Silicon MPS.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

Xem chi tiết `Trainer`, `Loop`, `Replay` và công thức CSV ở [bản tiếng Anh](README.md#pytorch-trainer-swage-train).
