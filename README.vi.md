<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-logo-light.png">
    <img alt="swage" src="assets/swage-logo-light.png" height="60">
  </picture>
</h1>

<h3 align="center">Huấn luyện, chạy GRPO RL và serve mô hình ngôn ngữ trên một GPU phổ thông.</h3>

<p align="center">
  <a href="#cài-đặt">Cài đặt</a> |
  <a href="#bắt-đầu-nhanh">Bắt đầu nhanh</a> |
  <a href="#python">Python</a> |
  <a href="#benchmark">Benchmark</a> |
  <a href="native/LLM.md">Hướng dẫn CLI</a> |
  <a href="README.md">English</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-console-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-console-light.png">
    <img alt="Giao diện web swage serve chạy Qwen3.5-4B kèm MTP có sẵn" src="assets/swage-console-light.png" width="880">
  </picture>
</p>

`swage` là CLI huấn luyện và inference mã nguồn mở viết bằng Rust và CUDA gốc (`swage_native.dll` hoặc `libswage_native.so`). Công cụ hỗ trợ Llama, Mistral, Qwen2, Qwen3 và `Qwen 3.5` Dense mà không cần runtime Python hay PyTorch.

## Cài đặt

Cần GPU NVIDIA Ampere trở lên (`sm_80`, `sm_86` hoặc `sm_89`) và CUDA runtime (`cublas`, `cublasLt`).

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.ps1 | iex
```

### Linux x64

```sh
curl -fsSL https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.sh | sh
```

### Python (`swage-ai`, không cần PyTorch hay `nvcc`)

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=python"
```

Các file wheel release đóng gói sẵn binary gốc và thư viện CUDA ngay trong `site-packages`. Bản pure wheel tự tải và kiểm SHA-256 gói GitHub Release tương ứng ở lần chạy đầu tiên.

| Tùy chọn | Nền tảng | Ghi chú |
| --- | --- | --- |
| [Windows x64 zip](https://github.com/codepawl/swage/releases/latest) | Windows x64 | Gói độc lập gồm `swage.exe` và `swage_native.dll` |
| [Linux x64 tar.gz](https://github.com/codepawl/swage/releases/latest) | Linux x86_64 | Gói độc lập gồm `swage` và `libswage_native.so` |
| [SKILL.md](skills/use-swage/SKILL.md) | AI agents | Tài liệu CLI và tham số cho coding agent |

## Bắt đầu nhanh

1. Kiểm tra CUDA và xác nhận không nạp Python hay PyTorch.

   ```sh
   swage doctor
   ```

   Kết quả JSON trả về `"ok": true`, `"torch_imported": false` và `"python_runtime": false`.

2. Mở chat hoặc chạy server tương thích OpenAI kèm giao diện web cục bộ.

   ```sh
   swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think --port 8080
   ```

   `swage serve` mở giao diện chat ở `http://127.0.0.1:8080/` và endpoint chuẩn OpenAI dưới `/v1`.

3. Xem kế hoạch VRAM, chạy QLoRA và thử adapter vừa xuất.

   ```sh
   swage plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all --rank 4 --targets all --length 8192 --lr 0.0001 --fit
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   `swage plan` chỉ tải mỗi `config.json`. Thêm `--pack --target-tokens-per-step 8192` khi dữ liệu SFT ngắn.

4. Chạy GRPO RL on-policy với verifier có sẵn (`math`, `json`, `exact`, `contains`).

   ```sh
   swage grpo Qwen/Qwen3.5-4B data/math_train.jsonl runs/qwen35-grpo --valid data/math_valid.jsonl --verifier math --fit --chat --no-think
   ```

   `swage grpo` dùng lại một bản nền NF4 đóng băng cho cả policy và reference log-prob.

Xem [native/LLM.md](native/LLM.md) cho cờ resume, nạp GGUF, DPO, DiLoCo, môi trường RLM nhiều lượt và định dạng JSONL.

## Python

Sau khi cài `swage-ai`, gọi thẳng engine gốc hoặc bọc `swage serve` ngay trong Python:

```python
import swage_ai

print(swage_ai.doctor())
print(swage_ai.plan("Qwen/Qwen2.5-7B", length=8192, rank=4))
result = swage_ai.generate("Qwen/Qwen3.5-4B", "Compute 17 * 23.", speculative="mtp", max_new_tokens=16)
print(result["completion"], result.get("decode_tokens_per_second"))

with swage_ai.Server("Qwen/Qwen3.5-4B", speculative="mtp", no_think=True, port=8080) as server:
    # Kết nối OpenAI client bất kỳ vào server.base_url ("http://127.0.0.1:8080/v1")
    print(server.health())
```

Context manager `Server` tự đợi `/health` lúc khởi động và tắt tiến trình con khi thoát.

## Benchmark

Toàn bộ số liệu bên dưới đo trên một card RTX 3060 12 GB. Xem bảng đầy đủ, giới hạn và script chạy lại tại [SWAGE-BENCH.md](SWAGE-BENCH.md) và [native/BENCHMARKS.md](native/BENCHMARKS.md).

### QLoRA 8K (`Qwen2.5-7B`, 2,10M token Wikipedia tiếng Việt mỗi seed)

| Seed | Trainer | Tokens/s | Tổng (s) | Đỉnh VRAM (GB) | Đỉnh RAM (GB) | Test loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

Các lượt 8K này chạy bản Windows `-Vendor` có cuDNN và stream embedding. Gói release chuẩn dùng FlashAttention tự viết.

### Inference, speculative decoding và RL nổi bật

| Tác vụ | Kết quả | Ghi chú |
| --- | --- | --- |
| `Qwen3-8B` + `DFlash-b16` (`K=15`) | 294.74 tok/s (`json`) | Khớp greedy tuyệt đối, `5.08x` vanilla |
| `Qwen3.5-9B` + MTP có sẵn (`K=3`) | 102.24 tok/s (`code`) | Khớp tuyệt đối `12/12`, `2.26x` vanilla |
| `Qwen3-8B` GRPO toán (`16` bước) | `13/20` lên `20/20` valid | `9,899 MiB` VRAM, rollout `134.81 tok/s` |
| `Qwen3.5-4B` RLM GRPO nhiều lượt | `1/20` lên `14/20` (`70%`) | `p = 0.000244`, nhanh hơn `2.60x` Pre-GRPO |
| `Qwen3.5-4B` GRPO batch (`B=4`) | 135.56 tok/s | `1.863x` so với MTP tuần tự, `+61 MiB` VRAM |

## Tính năng

### Inference và serving

- Server HTTP tương thích OpenAI (`swage serve`) với SSE streaming, Bearer auth, CORS, `--max-queue` và tool call.
- Giao diện web nhúng sẵn tại `GET /` gồm chat SSE, `<think>` và chart chỉ đọc cho `--runs-dir` (tắt bằng `--no-ui`).
- Speculative decoding qua `--speculative mtp` (`Qwen 3.5`), `DFlash` NF4+Marlin, `--draft-model` hoặc `--speculative suffix`.
- Đầu ra JSON có ràng buộc qua `llguidance` (`--json-object`, `--json-schema`, `response_format`).
- Prefix cache trên host RAM (`--prefix-cache-slots`), micro-batch cho `Qwen 3.5` (`--max-batch-size`) và mặc định BF16 `lm_head` khi kèm `--adapter`.

### Huấn luyện và RL

- QLoRA 4-bit gốc (NF4-64) tính bằng BF16, chọn lớp LoRA linh hoạt, `--pack` sequence packing và `--dpo`.
- GRPO on-policy trên 1 GPU (`swage grpo`) kèm verifier `math`, `json`, `exact`, `contains`, `cmd` và `http`.
- Môi trường GRPO nhiều lượt (`--env-url`, `--env-cmd`), `--resample-max-tries` kiểu DAPO và `swage train-draft`.
- Streaming DiLoCo (`swage coordinator` và `--diloco`) huấn luyện bất đồng bộ giữa nhiều máy qua LAN hoặc Tailscale.

### Định dạng và bộ nhớ

- Tải thẳng từ HuggingFace Hub với resume HTTP `Range` và kiểm tra SHA-256 LFS.
- Bộ nạp GGUF gốc (15 kiểu quant) cho `llama`, `mistral`, `qwen2`, `qwen3` và `qwen35`, hỗ trợ cú pháp `org/repo:quant`.
- Checkpoint đóng gói sẵn `swage pack` (`swage_nf4_v1` trong `safetensors`) cho cả training và inference.
- Tự căn `--fit`, offload checkpoint bất đồng bộ, stream embedding, nạp trước lớp từ RAM và tự tinh chỉnh cuBLASLt.

## Thiết bị hỗ trợ

| Nền tảng | Phạm vi đã kiểm chứng |
| --- | --- |
| Windows x64 | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K, Qwen2.5-14B, Qwen3-8B, `Qwen 3.5` (`0.8B` đến `27B`) |
| Linux x64 | Ubuntu 24.04.1, CUDA 12.8, NVIDIA L4 (`sm_89`), `Qwen3.5-0.8B` NF4/MTP/SFT đã kiểm chứng |
| macOS Apple Silicon (`swage-train`) | Bản PyTorch cũ huấn luyện bảng trên CPU và MPS |
| Ubuntu x64 và ARM64 (`swage-train`) | Bản PyTorch cũ huấn luyện trên CPU |

Mỗi tiến trình worker dùng một GPU. Dùng `swage coordinator` và `--diloco` để nối nhiều máy.

## Build từ mã nguồn

Build thư viện CUDA và binary Rust trên Windows:

```powershell
pwsh -NoProfile -File native/build.ps1 -Arch sm_86 -Vendor
cargo build --release --manifest-path rust/Cargo.toml
```

Trên Linux, chạy `bash native/build.sh --arch sm_80,sm_86,sm_89,compute_89` trước `cargo build --release --manifest-path rust/Cargo.toml`.

Đóng gói wheel `swage-ai` từ binary cục bộ:

```sh
python python/build_wheel.py --platform win_amd64 --bin rust/target/release/swage.exe --lib build/native/swage_native.dll --out dist
```

Chạy test:

```sh
cargo test --manifest-path rust/Cargo.toml
python -m unittest discover -s python/tests -v
```

## Các gói cũ

<details>
<summary>CLI Python cũ (<code>swage-cuda</code> và bản PyTorch <code>swage-train</code>)</summary>

`swage-cuda` (cần cài sẵn `nvcc` và Visual Studio C++ tools trên Windows) nằm trong `native/`:

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

`swage-train` (`v0.3.0`, huấn luyện mô hình PyTorch tùy chỉnh và CSV) tải từ [release v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0):

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

</details>
