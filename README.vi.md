# swage

**Huấn luyện và fine-tune mô hình ngôn ngữ trên phần cứng phổ thông.**

swage là framework huấn luyện mã nguồn mở tập trung vào bộ nhớ thấp, tốc độ ổn định và đo đạc tái lập. Công cụ chính là binary Rust độc lập `swage` đi kèm thư viện CUDA gốc (`swage_native.dll` hoặc `libswage_native.so`). Nó fine-tune Llama, Qwen2, Qwen3 và `Qwen 3.5` Dense (SFT, GRPO, inference MTP) trên GPU NVIDIA mà không cần cài Python hay PyTorch.

[Benchmark](SWAGE-BENCH.md) | [Hướng dẫn CLI](native/LLM.md) | [Thiết bị hỗ trợ](#thiết-bị-đã-kiểm-thử) | [English](README.md)

## Kết quả nổi bật ở 8K QLoRA

Qwen2.5-7B trên một RTX 3060 12 GB, NF4-64, LoRA Q/V hạng 4, 256 bước batch 1 ở độ dài 8.192 (2.097.152 token Wikipedia tiếng Việt mỗi seed, qua bốn chặng dừng và khôi phục).

| Seed dữ liệu, LoRA | Engine | Tốc độ gộp (tok/s) | Tổng thời gian (s) | Đỉnh VRAM (GB) | Đỉnh RAM (GB) | Test loss cuối |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

Số liệu trên chạy bằng bản Windows `-Vendor` có cuDNN và stream embedding. Gói release chuẩn dùng FlashAttention tự viết. Xem đủ bộ nhớ chia sẻ, bước chậm và giới hạn ở [SWAGE-BENCH.md](SWAGE-BENCH.md#paired-8k-qlora-across-210m-tokens).

## Bắt đầu nhanh trong 5 phút (binary `swage`)

Cần driver GPU NVIDIA (Ampere trở lên, `sm_80` / `sm_86` / `sm_89`) và CUDA runtime (`cublas`, `cublasLt`). Không cần cài Python hay PyTorch.

Gói release (`swage-windows-x64.zip` và `swage-linux-x64.tar.gz` kèm `SHA256SUMS.txt`) được build tự động bởi workflow `Release zero-Python binaries` khi gắn tag `v*`. Để tự build từ mã nguồn, xem [Build từ checkout](#build-và-kiểm-chứng-từ-checkout).

Cài bản release mới nhất bằng 1 dòng lệnh (có kiểm SHA-256):

```powershell
irm https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.ps1 | iex
```

```sh
curl -fsSL https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.sh | sh
```

Nếu dùng AI agent, gắn skill [skills/use-swage/SKILL.md](skills/use-swage/SKILL.md).

1. Hoặc tự giải nén gói release và giữ `swage` nằm cạnh `swage_native.dll` hoặc `libswage_native.so`.

2. Chạy một bước NF4 để kiểm tra CUDA và xác nhận không nạp Python hay PyTorch.

   ```sh
   swage doctor
   ```

   Kết quả JSON cần trả về `"ok": true`, `"torch_imported": false` và `"python_runtime": false`.

3. Xem kế hoạch bộ nhớ từ repo HuggingFace. Lệnh chỉ tải mỗi `config.json`.

   ```sh
   swage plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

4. Fine-tune đủ 7 lớp attention và MLP với `--fit` tự căn VRAM/RAM và tự chạy `--tune`.

   ```sh
   swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 --fit
   ```

   Với dữ liệu SFT ngắn, thêm `--pack --target-tokens-per-step 8192`. Thêm `--no-tune` nếu muốn bỏ bước chọn kernel cuBLASLt tự động trong `--fit`.

5. Chạy thử prompt ngay với adapter vừa xuất qua KV-cache và fused NF4 GEMV.

   ```sh
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   Chữ được in theo từng token ngay khi sinh. Thêm `--json` để xem `prefill_seconds`, `decode_seconds` và `decode_tokens_per_second`.

6. Chat nhiều lượt với `DFlash`, train LoRA cho draft hoặc chạy GRPO RL trực tiếp trên 1 card 12 GB.

   ```sh
   swage chat Qwen/Qwen3-8B --draft-model z-lab/Qwen3-8B-DFlash-b16 --no-think
   swage train-draft Qwen/Qwen3-8B z-lab/Qwen3-8B-DFlash-b16 data/train.jsonl data/valid.jsonl runs/draft-lora \
     --adapter runs/qwen-all/best --rank 8 --epochs 6 --no-think
   swage grpo Qwen/Qwen3-8B data/math_train.jsonl runs/grpo-math \
     --valid data/math_valid.jsonl --draft-model z-lab/Qwen3-8B-DFlash-b16 \
     --fit --no-think --chat --verifier math --steps 16 --group-size 4 --lr 0.00005
   ```

   Trên RTX 3060 12 GB (`Qwen3-8B` NF4 kèm `z-lab/Qwen3-8B-DFlash-b16`, `--no-think`, `fb=0`), `DFlash` đạt `247.52 tok/s` (`K=7`) và `283.85 tok/s` (`K=15`) ở `divisors`. Trên `json` đạt `218.88` (`K=7`) và `294.74 tok/s` (`K=15`), trên `math` đạt `188.42` (`K=7`) và `249.28 tok/s` (`K=15`), trên `coding` đạt `171.92` (`K=7`) và `208.17 tok/s` (`K=15`). Cả 8 lượt tiếng Anh khớp tuyệt đối đầu ra vanilla (`exact=True`). Trên tiếng Việt (`vi`), `K=7` đạt `71.03 tok/s` so với `58.01 tok/s` vanilla (`K=7` và `K=15` khớp nhau tuyệt đối, lệch 1 chỗ near-tie so với vanilla FP32).

   `swage train-draft` dùng tối đa `7.54 GB` VRAM (`3.23M` tham số trainable). Trên bài thử 24 mẫu JSON sau QLoRA (`in_node`), nó kéo acceptance từ `0.17/7` lên `2.29/7` (`+2.12` token mỗi lượt verify, `32.3` lên `42.3 tok/s` so với `48.1 tok/s` vanilla). Dùng `--draft-adapter runs/draft-lora` với `swage generate` hoặc `swage chat` để tự merge LoRA vào trọng số draft lúc nạp (đặt `SWAGE_DFLASH_UNMERGED_LORA=1` nếu muốn chạy rời).

   `swage grpo` chạy GRPO PPO-clip kèm KL Schulman và 4 verifier có sẵn (`math`, `json`, `exact`, `contains`). Nó dùng lại đúng 1 bản trọng số NF4 Marlin làm reference model ngay cạnh rollout `DFlash`. Trên `Qwen3-8B` NF4 kèm `DFlash-b16` (`RTX 3060 12 GB`, `9,899 / 12,288 MiB` VRAM, `ckpt=0/36`, `prompts_per_step=3`, `group_size=4`, `beta=0.04`, `lr=5e-5`), tỷ lệ giải đúng trên tập `valid` tăng từ `13/20` (`65%`) ở bước 0 lên `15/20` (`75%`) bước 4, `18/20` (`90%`) bước 8 và `20/20` (`100%`) ở bước 12 và 16. Rollout trung bình `134.81 tok/s` (`4.99 token/verify`) trong tổng `268.91s` (`10` bước cập nhật, `6` bước zero-variance tự bỏ qua). Nạp lại `best/` qua `swage generate --speculative dflash` giải đúng mẫu giữ riêng ở `179.31 tok/s` (`5.69 token/verify`).

7. Huấn luyện và chạy inference gốc dòng `Qwen 3.5` Dense hybrid (Gated DeltaNet kèm full attention `head_dim=256` partial-RoPE có gate) trên 1 card 12 GB.

   ```sh
   swage generate Qwen/Qwen3.5-9B "Compute 17 * 23. Reply with only the integer." \
     --fit --nf4 --quantize-lm-head --chat --no-think --max-new-tokens 16
   swage generate Qwen/Qwen3.5-9B "Write a binary search function in Python." \
     --fit --nf4 --quantize-lm-head --speculative mtp --chat --no-think --max-new-tokens 128
   swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think --port 8080 --api-key local-key
   swage train Qwen/Qwen3.5-4B data/train.jsonl data/valid.jsonl runs/qwen35-sft \
     --rank 8 --targets all --fit --no-think --epochs 3 --length 256 --lr 0.0002
   swage grpo Qwen/Qwen3.5-4B data/math_train.jsonl runs/qwen35-grpo \
     --valid data/math_valid.jsonl --rank 8 --targets all --fit --chat --no-think \
     --verifier math --draft-tokens 2 --steps 10 --prompts-per-step 4 --group-size 4 --lr 0.00005
   ```

   Trên RTX 3060 12 GB (0 Python, 0 PyTorch), `Qwen3.5-0.8B` NF4 đạt `219.78 tok/s` decode (`84.78 tok/s` FP32). `Qwen3.5-4B` NF4 ăn `3,763 / 12,288 MiB` VRAM và decode tiếng Việt `74.76 tok/s`. `Qwen3.5-9B` NF4 (untied `lm_head` kèm `host_embeddings`) ăn `5,456 / 12,288 MiB` VRAM và decode tiếng Việt `44.79 tok/s` (`44.09 tok/s` coding).

   Thêm `--speculative mtp` để nạp sẵn `15` tensor `mtp.*` có trong checkpoint kèm rollback snapshot liên tục cho Gated DeltaNet (mặc định `--draft-tokens 2`, hỗ trợ `1..4`, không cần model draft ngoài). Trên `Qwen3.5-9B` NF4 (`6.22` đến `6.37 GB` VRAM, `12/12` lượt `exact=True`), coding tăng từ `45.32` lên `92.92 tok/s` ở `K=2` (accept `83/87`, `2.05x`) và `102.24 tok/s` ở `K=3` (`93/102`, `2.26x`). Tiếng Việt tăng từ `43.99` lên `73.66 tok/s` (`K=2`, `53/84`, `1.67x`), toán từ `43.67` lên `70.65 tok/s` (`K=2`, `35/56`, `1.62x`).

   Trên `Qwen3.5-4B` NF4 (`4.13` đến `4.50 GB` VRAM), tiếng Việt tăng từ `72.08` lên `105.30 tok/s` (`K=2`, `exact=True`), toán từ `73.96` lên `106.30 tok/s` (`K=2`, `exact=True`), coding từ `74.27` lên `121.30 tok/s` (`K=2`, `81/92`, đạt `126.93 tok/s` ở `K=4` với 1 khoảng trắng lệch nhẹ do làm tròn BF16 MMA). Trên `Qwen3.5-0.8B` FP32, `K=2` khớp từng byte với vanilla (`87.7` lên `119.9 tok/s` coding, `85.8` lên `88.9 tok/s` tiếng Việt, `88.2` lên `109.0 tok/s` toán). Ở bản `0.8B` NF4, sai số làm tròn BF16 TensorCore lúc verify có thể đảo argmax sít sao nên dùng FP32 khi cần khớp tuyệt đối. Bài `swage chat Qwen3.5-4B --speculative mtp` 2 lượt nhớ chuẩn `7419` ở `103.6 tok/s` (accept `2.00/2`).

   QLoRA gốc cho `Qwen 3.5` Dense hỗ trợ đủ 10 target tuyến tính (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`), lưu định dạng PEFT và nạp lại bằng `--adapter` trên `generate` và `chat`. Trên `Qwen3.5-4B` NF4 (`rank=8`, `15.24M` tham số, đỉnh `5,732 MiB` VRAM, 24 train / 8 valid JSON, 3 epoch), `valid_loss` giảm từ `0.9940` xuống `0.1123` trong `72.92s` (`33.9 tok/s`). Nạp lại `best/` kèm `--speculative mtp` trả đúng JSON ở `93.7 tok/s` decode (accept `22/24`, `2.83 tok/verify`, `4,376 MiB` VRAM). Trên `Qwen3.5-9B` NF4 (`rank=8`, `qv`, `host_embeddings=true`, 6 mẫu, 1 epoch), `valid_loss` giảm từ `1.0073` xuống `0.3039` trong `8.12s` (`25.3 tok/s`, đỉnh `8,366 MiB` VRAM).

   `swage grpo` trên `Qwen3.5-4B` NF4 dùng lại 1 bản nền đóng băng cho policy và reference log-prob cùng rollout `mtp.*` có sẵn (`--draft-tokens 0` để tắt). Trên bài toán 40 train / 20 valid (`rank=8`, `all`, `10` bước, `9` bước cập nhật optimizer thật, đỉnh `5,612 MiB` VRAM, `111.67s`), tỷ lệ đúng greedy trên `valid` tăng từ `8/20` (`40.0%`) lên đỉnh `15/20` (`75.0%`) ở bước 5 (`11/20` ở bước 10). Rollout MTP `K=2` đạt `59.09 tok/s` (`2.70 tok/verify`) so với `48.74 tok/s` khi tắt MTP (`1.21x`), nạp lại `best/` giải đúng mẫu mới ở `73.2 tok/s` (accept `7/8`, `4,307 MiB` VRAM). Với rollout có 2 dòng giải ngắn, MTP `K=2` đạt `66.57 tok/s` so với `48.50 tok/s` khi tắt MTP (`1.37x`).

8. Chạy server RLM ngữ cảnh dài có prefix cache trên host RAM và huấn luyện agent bằng multi-turn masked GRPO trên 1 card 12 GB.

   ```sh
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think \
     --prefix-cache-slots 8 --max-batch-size 4 --port 8080
   python examples/rlm/rlm_env_server.py --port 8765 --max-turns 3 --format-bonus 0.15
   python examples/rlm/rlm_client.py --base-url http://127.0.0.1:8080 --context-file notes.txt --question "Sum APPROVED net amounts."
   swage grpo Qwen/Qwen3.5-4B data/train.jsonl runs/rlm-grpo \
     --valid data/valid.jsonl --rank 8 --targets all --steps 16 \
     --prompts-per-step 2 --group-size 4 --max-turns 3 --max-turn-tokens 512 \
     --length 1920 --env-url http://127.0.0.1:8765/step --chat --no-think --lr 0.00003
   ```

   Kết quả kiểm chứng 3 chiều trên `Qwen3.5-4B` NF4 (`RTX 3060 12 GB`, 20 bài tổng hợp log có nhiễu giữ riêng, greedy `temperature=0.0`). Quá trình huấn luyện chạy 16 bước multi-turn masked GRPO (đỉnh `8,126 MiB` VRAM, 0 runtime Python trong `swage`).

   | Cấu hình | Pass / N | Accuracy | Wilson 95% CI | Completion tokens | Thời gian (s) | Cache ratio |
   | --- | ---: | ---: | --- | ---: | ---: | ---: |
   | Direct 4B (`length=4608`, `max_tokens=1024`) | 0/20 | 0.0% | `[0.000, 0.161]` | 20,480 | 453.3 | 0.0% |
   | Pre-GRPO RLM 4B (`max_turns=3`, `max_turn_tokens=512`) | 1/20 | 5.0% | `[0.009, 0.236]` | 21,386 | 276.5 | 45.1% |
   | Post-GRPO RLM 4B (`best/` qua `swage serve`) | 14/20 | 70.0% | `[0.481, 0.855]` | 7,265 | 106.2 | 42.4% |

   Cả 20 lượt Direct 4B đều chạm trần 1,024 token đầu ra. Post-GRPO RLM vượt Pre-GRPO RLM với kiểm định exact paired McNemar `p = 0.000244` (`13` thắng, `0` thua), giảm 66% số token sinh ra và nhanh hơn `2.60x` (`4.27x` so với Direct 4B).

   Rollout multi-turn GRPO gộp batch bất đồng bộ (`ragged_batch`, `B=4`) đạt `135.56 tok/s` so với `72.75 tok/s` của rollout MTP tuần tự (`K=2`), tức nhanh hơn `1.863x`. Đỉnh VRAM chỉ tăng `61 MiB` (`8,241` so với `8,180 MiB`) và cả 20 lượt valid greedy khớp tuyệt đối đầu ra tuần tự. `swage serve` mặc định giữ BF16 `lm_head` khi nạp `--adapter`. Truyền `--quantize-lm-head` nếu muốn ép lượng tử NF4 cho `lm_head`.

Xem [native/LLM.md](native/LLM.md) cho dừng/tiếp tục giữa epoch, cờ bộ nhớ thủ công, sequence packing, cache HuggingFace và định dạng JSONL. Xem [native/BENCHMARKS.md](native/BENCHMARKS.md) để chạy lại các bài so sánh.

### Các tính năng chính của `swage`

- Binary Rust duy nhất (`swage`, khoảng 13 MB trên Windows release) gọi thẳng `swage_native.dll` hoặc `libswage_native.so`, không cần Python hay PyTorch.
- Đầu ra JSON có ràng buộc qua `llguidance` (`--json-object`, `--json-schema`, `response_format` chuẩn OpenAI, tự nhường `</think>` trước khi khóa schema và có ô chọn trong web console).
- Lệnh `swage pack` đóng gói NF4-64 (`swage_nf4_v1`) ngay trong file `safetensors` mở kèm `swage_quant_config.json`, dùng thẳng cho cả huấn luyện QLoRA lẫn inference.
- Bộ nạp GGUF gốc hỗ trợ 15 kiểu quant GGML (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) cho `llama`, `mistral`, `qwen2`, `qwen3` và `qwen35`. Truyền file `.gguf` cục bộ hoặc `org/repo:quant` thẳng cho `download`, `plan`, `generate`, `chat`, `serve`, `train`, `grpo` và `pack`.
- Thanh tiến trình terminal Monochrome Telemetry (`indicatif` + `OSC 9;4`, tắt bằng `SWAGE_NO_UI=1`, hỗ trợ `--json` ở `doctor`/`plan`).
- Server HTTP tương thích OpenAI (`swage serve`) kèm giao diện web cục bộ nhúng sẵn tại `GET /` (Chat SSE + `<think>`, chart SVG chỉ đọc cho training runs qua `--runs-dir <dir>`, mẫu API, tắt bằng `--no-ui`) và giữ `/health`, `/v1/models`, `/v1/models/{id}` không bị chặn khi GPU đang sinh. Hỗ trợ `/v1/chat/completions`, `/v1/completions`, `response_format`, `--max-queue` (`503`), Bearer auth, CORS, tool call XML/JSON, prefix cache nhiều slot trên host RAM (`--prefix-cache-slots`), micro-batch cho `Qwen 3.5` (`--max-batch-size`) và mặc định giữ BF16 `lm_head` khi nạp `--adapter`.
- QLoRA 4-bit (NF4-64) tính bằng BF16 và lưu hệ số scale BF16 chính xác.
- Chọn lớp LoRA linh hoạt (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, preset `qv`, `attn`, `mlp`, `all`) kèm `--alpha`.
- Tự căn `--fit`, offload checkpoint bất đồng bộ, stream embedding, nạp trước lớp NF4 đóng băng từ RAM và tự bật `--tune` (`--no-tune` để tắt).
- Hỗ trợ `--pack` đóng gói nhiều mẫu ngắn với block-diagonal FlashAttention, reset vị trí RoPE và `--target-tokens-per-step` tự gom theo ngân sách token.
- Hỗ trợ `--dpo` trên 1 GPU (`--beta`, JSONL `prompt`/`chosen`/`rejected`) dùng lại đúng 1 bản trọng số NF4 làm reference model.
- Hỗ trợ RL on-policy `swage grpo` gốc trên 1 GPU (verifier `math`, `json`, `exact`, `contains`, `cmd`, `http`, PPO clip, KL Schulman, `--resample-max-tries` kiểu DAPO, multi-turn masked rollout qua `--env-url` / `--env-cmd`, rollout `DFlash` và rollout `ragged_batch` cho `Qwen 3.5`) dùng chung trọng số NF4 Marlin.
- Hỗ trợ huấn luyện và inference gốc `Qwen 3.5` Dense hybrid (`0.8B` đến `9B`) gồm QLoRA SFT, `--pack`, `--target-tokens-per-step`, `--dpo`, `--diloco`, `--resume`, GRPO kèm `--speculative mtp` và `--adapter` PEFT.
- Mở hỗ trợ `mistral` khi `--length` nằm trong `sliding_window` (không cần thêm kernel mới).
- Streaming DiLoCo (`swage coordinator` và `--diloco`) giúp nhiều máy qua LAN hoặc Tailscale train bất đồng bộ bằng mảnh LoRA BF16 chạy nền chồng lấp với bước GPU.
- Lệnh `generate` và `chat` nhiều lượt có KV-cache, fused `nf4::gemv` khi decode, live streaming, `--chat`, `--system` và `--no-think`.
- Giải mã suy đoán bằng `--speculative suffix`, `--draft-model` hoặc `DFlash` NF4+Marlin gốc, kèm tự lùi (adaptive fallback) và `--draft-adapter`.
- Huấn luyện LoRA cho `DFlash` trên 1 GPU qua `swage train-draft` (mục tiêu block-diffusion, trọng số theo slot và tự lưu checkpoint `valid` tốt nhất).
- Tích hợp sẵn chat template (`chatml`, `llama3`, `llama2`, `plain`) cho dữ liệu `messages` JSONL ở cả SFT và DPO (chỉ tính loss lượt `assistant`, có `--no-think` cho SFT và hỗ trợ mảng EOS của Llama 3.x).
- Tải và cache safetensors trực tiếp từ HuggingFace Hub với resume HTTP `Range` và kiểm tra SHA-256 LFS.
- Dừng và tiếp tục giữa epoch với tích lũy gradient theo số token có nhãn, giới hạn chuẩn gradient, warmup và giảm tuyến tính.

## Gói wheel Python (`swage-cuda`)

Nếu muốn dùng CLI Python không PyTorch, cài `swage-cuda`. Cần Python 3.11+, CUDA Toolkit (`nvcc` và cuBLAS) và Visual Studio x64 C++ tools trên Windows.

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
swage-cuda doctor
```

`swage-cuda` có cùng bộ lệnh `doctor`, `download`, `plan`, `train`, `coordinator` và `generate` với binary Rust `swage`.

## Thiết bị đã kiểm thử

| Nền tảng | Phạm vi đã kiểm chứng |
| --- | --- |
| Windows x64 (`swage` / `swage-cuda`) | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K QLoRA, Qwen2.5-14B lượt ngắn, Qwen3-1.7B parity |
| Linux x64 (`swage` / `swage-cuda`) | Ubuntu 24.04.1, CUDA 12.8, NVIDIA L4 (`sm_89`), `58/58` test Rust GPU, `Qwen3.5-0.8B` NF4/MTP/SFT đã kiểm chứng |
| macOS Apple Silicon (`swage-train`) | Huấn luyện bảng trên CPU và MPS, fine-tune head, khôi phục và dự đoán trên M5 |
| Ubuntu x64 và ARM64 (`swage-train`) | Huấn luyện CPU, khôi phục checkpoint, xuất và dự đoán |

Mỗi tiến trình worker dùng một GPU. Dùng `swage coordinator` và `--diloco` để nối nhiều máy qua LAN hoặc Tailscale bất đồng bộ.

## Build và kiểm chứng từ checkout

```sh
pwsh -NoProfile -File native/build.ps1 -Arch sm_86 -Vendor
cargo build --release --manifest-path rust/Cargo.toml
```

Trên Linux, chạy `bash native/build.sh --arch sm_80,sm_86,sm_89,compute_89` trước `cargo build --release`.

## Bản PyTorch (`swage-train`)

[Gói wheel v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0) giữ lại `swage-train` cho mô hình PyTorch tùy chỉnh, phân loại bảng CSV và Apple Silicon MPS.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

Xem chi tiết `Trainer`, `Loop`, `Replay` và công thức CSV ở [bản tiếng Anh](README.md#pytorch-trainer-swage-train).
