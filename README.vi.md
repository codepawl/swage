<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-logo-light.png">
    <img alt="swage" src="assets/swage-logo-light.png" height="60">
  </picture>
</h1>

<h3 align="center">Huấn luyện, chạy GRPO RL và serve mô hình ngôn ngữ trên GPU NVIDIA phổ thông.</h3>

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
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-cli-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-cli-light.png">
    <img alt="Output CLI thật của swage khi chạy doctor, plan --fit và huấn luyện trên GPU NVIDIA" src="assets/swage-cli-light.png" width="880">
  </picture>
</p>

`swage` là CLI huấn luyện và inference mã nguồn mở viết bằng Rust và CUDA gốc (`swage_native.dll` hoặc `libswage_native.so`). Công cụ hỗ trợ Llama, Mistral (`mistral3`/`ministral3`), Phi (`phi3`), Gemma (`gemma3`/`gemma4`), `gemma-embedding`, `modern-bert`/`bert`, Qwen2, Qwen3, `Qwen 3.5` Dense/MoE, `qwen3_moe` và `gpt_oss` trên GPU NVIDIA phổ thông mà không cần runtime Python, PyTorch hay NCCL.

## Cài đặt

Cần GPU NVIDIA Ampere trở lên (`sm_80..sm_120`). Các wheel runtime `cublas` và `cublasLt` còn thiếu sẽ được tự tải từ PyPI ở lần chạy đầu tiên (đặt `SWAGE_NO_AUTO_CUDA=1` hoặc `HF_HUB_OFFLINE=1` để tắt).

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

2. Mở chat ngay trên terminal hoặc chạy server headless tương thích OpenAI/Anthropic.

   ```sh
   swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think --port 8080
   ```

   `swage serve` mở API dưới `/v1` và trả JSON danh sách endpoint ở `GET /`. Để có giao diện chat đầy đủ (nhiều thread, highlight code, diff và tools), nối vào [Batten](https://github.com/codepawl/batten) (`templates/providers/swage-local.toml`) hoặc bất kỳ client OpenAI/Anthropic nào như Open WebUI, Cursor hay Codex.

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

Toàn bộ số liệu bên dưới đo trên RTX 3060 12 GB. Xem bảng đầy đủ (gồm cả `2x NVIDIA L4 24 GB`), giới hạn và script chạy lại tại [SWAGE-BENCH.md](SWAGE-BENCH.md) và [native/BENCHMARKS.md](native/BENCHMARKS.md).

### Training và RL (`swage` vs Unsloth / TRL)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-bench-train-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-bench-train-light.png">
    <img alt="So sánh Training và RL: swage vs Unsloth và TRL trên RTX 3060 12 GB" src="assets/swage-bench-train-light.png" width="880">
  </picture>
</p>

### QLoRA 8K (`Qwen2.5-7B`, 2,10M token Wikipedia tiếng Việt mỗi seed)

| Seed | Trainer | Tokens/s | Tổng (s) | Đỉnh VRAM (GB) | Đỉnh RAM (GB) | Test loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

Các lượt 8K này chạy bản Windows `-Vendor` có cuDNN và stream embedding. Gói release chuẩn dùng FlashAttention tự viết.

### Inference và speculative decoding (`swage` vs `llama.cpp`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-bench-infer-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-bench-infer-light.png">
    <img alt="So sánh Inference: swage NF4-64 vs llama.cpp b13604 Q4_K_M trên Qwen3-8B DFlash-b16, RTX 3060 12 GB" src="assets/swage-bench-infer-light.png" width="880">
  </picture>
</p>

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

- Server HTTP tương thích OpenAI (`swage serve`) với SSE streaming, Bearer auth (bắt buộc `--allow-unauthenticated` khi bind ngoài loopback mà không có `--api-key`), CORS tùy chọn (`--cors-origin`), `--max-queue`, tool call, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize` và Prometheus `/metrics`.
- `GET /` headless trả JSON danh sách endpoint kèm gợi ý nối [Batten](https://github.com/codepawl/batten) (`templates/providers/swage-local.toml`) hoặc client OpenAI/Anthropic. Dùng `swage chat` để thử nhanh trên terminal và `--tensorboard-dir` / `--wandb-project` để xem biểu đồ training.
- Speculative decoding qua `--speculative mtp` (`Qwen 3.5`), `DFlash` NF4+Marlin, `--draft-model` hoặc `--speculative suffix`.
- Đầu ra có ràng buộc qua `llguidance` (`json_object`, `json_schema`, `regex` và Lark `grammar`), kèm `min_p`, presence/frequency penalty, `logprobs` và `n > 1`.
- `--kv-cache-quant q8_0`, PagedAttention GPU Radix (`--paged-kv-pages`), prefix cache RAM + đĩa (`SWAGEKV1`, `--prefix-cache-dir`), hoán đổi Multi-LoRA trực tiếp (`--adapter-spec`, `--adapters-dir`), JIT multi-model router (`--models-dir`, `--keep-alive`), template `minijinja` (`--chat-template jinja`) và vision tower `SigLIP`/`Qwen3.5-VL` (`--mmproj`).

### Huấn luyện và RL

- QLoRA 4-bit gốc (NF4-64) tính bằng BF16, chọn lớp LoRA linh hoạt, `--rslora`, `--optim adamw8bit`, `--qat int4|fp8`, `--lr-schedule linear|cosine|wsd`, `--pack` sequence packing, `--dpo` và MoE QLoRA/GRPO backward (`--n-cpu-moe` cho hybrid CPU+GPU).
- GRPO on-policy (`swage grpo`) với `grpo`/`dr_grpo`/`dapo`/`cispo`, GSPO (`--is-level sequence`), verifier `math`, `json`, `exact`, `contains`, `cmd` và `http` chạy song song, môi trường nhiều lượt (`--env-url`, `--env-cmd`), `--jsonl` và `swage train-draft`.
- Hỗ trợ đa GPU không cần NCCL qua `--device <id>`, `swage train --devices 0,1 --sync-mode diloco|exact-ddp`, `swage plan --devices 0,1 --tensor-split ...` và Streaming DiLoCo qua LAN/Tailscale (`swage coordinator --token <secret>`).
- Gộp và xuất model gốc: `swage merge` (hỗ trợ Phi-3 fused `qkv_proj`/`gate_up_proj`) và `swage export-gguf` (`f16`, `q8_0`, `q4_k_m`).
- Telemetry TensorBoard TFRecord và W&B không cần Python (`--tensorboard-dir`, `--wandb-project`, `--wandb-run`).

### Định dạng và bộ nhớ

- Tải thẳng từ HuggingFace Hub với resume HTTP `Range` và kiểm tra SHA-256 LFS.
- Bộ nạp GGUF gốc (16 kiểu quant gồm `MXFP4` type 39, split multi-part shard, native CUDA GEMV cho `Q4_K`/`Q6_K`/`Q8_0`) cho `llama`, `mistral`, `mistral3`, `phi3`, `gemma3`, `gemma4`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3moe` và `gptoss`, hỗ trợ cú pháp `org/repo:quant`.
- Checkpoint đóng gói sẵn `swage pack` (`swage_nf4_v1` trong `safetensors`) cho cả training và inference.
- Tự căn `--fit` (dùng GiB nhị phân `1024^3`), offload checkpoint bất đồng bộ, stream embedding, nạp trước lớp từ RAM và tự tinh chỉnh cuBLASLt.

## Thiết bị hỗ trợ

| Nền tảng | Phạm vi đã kiểm chứng |
| --- | --- |
| Windows x64 | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K, Qwen2.5-14B, Qwen3-8B, `Qwen 3.5` (`0.8B` đến `27B`, `35B-A3B`) |
| Linux x64 | Ubuntu 22.04/24.04, CUDA 12.4/12.8, `2x NVIDIA L4 24 GB` (`sm_89`), `150/150` test Rust GPU xanh, P2P `peer_access`, `exact-ddp`/`diloco`, `Qwen3.5-27B` resident |

Hỗ trợ từ một GPU NVIDIA phổ thông tới máy nhiều GPU (`--devices 0,1 --sync-mode diloco|exact-ddp`, `swage plan --devices 0,1`) và DiLoCo qua LAN/Tailscale (`swage coordinator --token <secret>`). Turing `sm_75`, Apple Metal và AMD ROCm nằm ngoài phạm vi CUDA Ampere+.

## Thuật ngữ nhanh

- `NF4-64`: lượng tử hóa trọng số 4-bit NormalFloat, mỗi nhóm 64 phần tử có 1 scale.
- `MTP`: đầu Multi-Token Prediction tích hợp sẵn trong `Qwen 3.5` để tăng tốc speculative decoding.
- `DFlash`: mô hình draft rời kèm xác thực block song song.
- `rsLoRA`: hệ số tỷ lệ Rank-Stabilized LoRA (`alpha / sqrt(rank)`) cho rank lớn.
- `DiLoCo`: huấn luyện phân tán ít giao tiếp, đồng bộ fragment giữa nhiều GPU hoặc máy mà không cần NCCL.
- `sm_86` / `sm_89`: kiến trúc CUDA NVIDIA (Ampere RTX 30xx / Ada RTX 40xx và L4).
- `-Vendor`: cờ build Windows tùy chọn bật kernel cuDNN và CUTLASS bên cạnh FlashAttention tự viết.

## Build từ mã nguồn

Build thư viện CUDA và binary Rust trên Windows. Nên dùng PowerShell 7 (`pwsh`), hoặc Windows PowerShell 5.1. Chọn `-Arch sm_86` cho RTX 30xx hoặc `-Arch sm_89` cho RTX 40xx:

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

`swage-train` (`v0.3.0`, đã gỡ khỏi `main` để repo gọn zero-Python) vẫn tải được từ [release v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0):

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

</details>
