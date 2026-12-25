# swage

**Train and fine-tune language models on everyday hardware.**

swage is an open-source training framework focused on low memory, predictable speed, and reproducible evaluation. Its primary CLI, `swage`, is a standalone Rust binary with a native CUDA backend (`swage_native.dll` or `libswage_native.so`). It fine-tunes Llama, Qwen2, Qwen3, and `Qwen 3.5` Dense (with SFT, GRPO, and MTP inference) on NVIDIA GPUs with zero Python or PyTorch.

[Benchmarks](SWAGE-BENCH.md) | [CLI guide](native/LLM.md) | [Platforms](#platforms) | [Tiếng Việt](README.vi.md)

## Headline 8K QLoRA results

Qwen2.5-7B on one RTX 3060 12 GB, NF4-64, rank 4 Q/V LoRA, 256 batch-one updates at length 8,192 (2,097,152 Vietnamese Wikipedia targets per seed across four resumed segments).

| Data, LoRA seeds | Trainer | All-step tokens/s | Wall (s) | Peak VRAM (GB) | Peak RAM (GB) | Test loss (end) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

These runs used the Windows `-Vendor` build with cuDNN attention and streamed embeddings. The standard release library builds native FlashAttention only. Full numbers, shared GPU memory readings, slow steps, and caveats live in [SWAGE-BENCH.md](SWAGE-BENCH.md#paired-8k-qlora-across-210m-tokens).

## Five-minute quick start (`swage` binary)

Requires an NVIDIA GPU driver (Ampere or newer, `sm_80` / `sm_86` / `sm_89`) and the CUDA runtime (`cublas` and `cublasLt`). No Python or PyTorch install is required.

Release bundles (`swage-windows-x64.zip` and `swage-linux-x64.tar.gz` with `SHA256SUMS.txt`) are built by the `Release zero-Python binaries` GitHub workflow on `v*` tags. To build from a checkout instead, see [Verify from a checkout](#verify-from-a-checkout).

Install the latest release with one command and SHA-256 verification:

```powershell
irm https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.ps1 | iex
```

```sh
curl -fsSL https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.sh | sh
```

For AI coding agents, link or copy [skills/use-swage/SKILL.md](skills/use-swage/SKILL.md).

1. Or extract the release archive and keep `swage` next to `swage_native.dll` or `libswage_native.so`.

2. Run one NF4 update to verify CUDA and confirm neither Python nor PyTorch is loaded.

   ```sh
   swage doctor
   ```

   It prints JSON with `"ok": true`, `"torch_imported": false`, and `"python_runtime": false`.

3. Check the memory plan for a HuggingFace repo ID. Only `config.json` is downloaded.

   ```sh
   swage plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

4. Fine-tune all seven attention and MLP projections with automatic VRAM/RAM fitting and cuBLASLt tuning.

   ```sh
   swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 --fit
   ```

   For short SFT chat or instruction rows, add `--pack --target-tokens-per-step 8192`. Pass `--no-tune` to skip automatic cuBLASLt profiling under `--fit`.

5. Generate text from the exported PEFT adapter with KV-cache and fused NF4 GEMV decode.

   ```sh
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   Output streams token by token. Pass `--json` to print timing metrics including `prefill_seconds`, `decode_seconds`, and `decode_tokens_per_second`.

6. Run multi-turn chat, train a DFlash LoRA draft adapter, or run on-policy GRPO RL on one 12 GB GPU.

   ```sh
   swage chat Qwen/Qwen3-8B --draft-model z-lab/Qwen3-8B-DFlash-b16 --no-think
   swage train-draft Qwen/Qwen3-8B z-lab/Qwen3-8B-DFlash-b16 data/train.jsonl data/valid.jsonl runs/draft-lora \
     --adapter runs/qwen-all/best --rank 8 --epochs 6 --no-think
   swage grpo Qwen/Qwen3-8B data/math_train.jsonl runs/grpo-math \
     --valid data/math_valid.jsonl --draft-model z-lab/Qwen3-8B-DFlash-b16 \
     --fit --no-think --chat --verifier math --steps 16 --group-size 4 --lr 0.00005
   ```

   On one RTX 3060 12 GB (`Qwen3-8B` NF4 with `z-lab/Qwen3-8B-DFlash-b16`, `--no-think`, `fb=0`), `DFlash` reaches `247.52 tok/s` (`K=7`) and `283.85 tok/s` (`K=15`) on `divisors`. It hits `218.88` (`K=7`) and `294.74 tok/s` (`K=15`) on `json`, `188.42` (`K=7`) and `249.28 tok/s` (`K=15`) on `math`, and `171.92` (`K=7`) and `208.17 tok/s` (`K=15`) on `coding`. All eight English runs match vanilla output verbatim (`exact=True`). On Vietnamese (`vi`), `K=7` reaches `71.03 tok/s` vs `58.01 tok/s` vanilla (`K=7` and `K=15` match each other verbatim, one near-tie vs FP32 vanilla).

   `swage train-draft` peaks at `7.54 GB` VRAM (`3.23M` trainable parameters). On a 24-row QLoRA JSON test (`in_node`), it raises acceptance from `0.17/7` to `2.29/7` (`+2.12` tokens per verify, `32.3` to `42.3 tok/s` vs `48.1 tok/s` vanilla). Pass `--draft-adapter runs/draft-lora` to `swage generate` or `swage chat` to merge the adapter into draft weights on load with zero extra runtime LoRA calls (set `SWAGE_DFLASH_UNMERGED_LORA=1` to keep LoRA unmerged).

   `swage grpo` runs native PPO-clipped GRPO with Schulman KL penalty and built-in `math`, `json`, `exact`, and `contains` verifiers. It reuses one frozen NF4 base as the reference model alongside live Marlin DFlash rollouts. On `Qwen3-8B` NF4 with `DFlash-b16` (`RTX 3060 12 GB`, `9,899 / 12,288 MiB` VRAM, `ckpt=0/36`), we ran `prompts_per_step=3`, `group_size=4`, `beta=0.04`, and `lr=5e-5`.

   Greedy held-out math pass rate starts at `13/20` (`65%`) and climbs to `15/20` (`75%`) at step 4. It reaches `18/20` (`90%`) at step 8 and `20/20` (`100%`) at steps 12 and 16. Rollouts average `134.81 tok/s` (`4.99 tokens/verify`) across `268.91s` total (`10` optimizer steps, `6` zero-variance steps skipped). Reloading `best/` with `swage generate --speculative dflash` solves a held-out prompt at `179.31 tok/s` (`5.69 tokens/verify`).

7. Train and run native `Qwen 3.5` Dense hybrid models (Gated DeltaNet plus partial-RoPE gated full attention) on one 12 GB GPU.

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

   On RTX 3060 12 GB with zero Python and zero PyTorch, `Qwen3.5-0.8B` NF4 reaches `219.78 tok/s` decode (`84.78 tok/s` FP32). `Qwen3.5-4B` NF4 uses `3,763 / 12,288 MiB` VRAM and decodes Vietnamese at `74.76 tok/s`. `Qwen3.5-9B` NF4 (untied `lm_head` with `host_embeddings`) uses `5,456 / 12,288 MiB` VRAM and decodes Vietnamese at `44.79 tok/s` (`44.09 tok/s` coding).

   Adding `--speculative mtp` loads the checkpoint's built-in 15-tensor `mtp.*` head with contiguous Gated DeltaNet snapshot rollback (default `--draft-tokens 2`, supports `1..4`, zero external draft model). On `Qwen3.5-9B` NF4 (`6.22` to `6.37 GB` VRAM, `12/12` runs verbatim `exact=True`), coding climbs from `45.32` to `92.92 tok/s` at `K=2` (`83/87` accepted, `2.05x`) and `102.24 tok/s` at `K=3` (`93/102` accepted, `2.26x`). Vietnamese climbs from `43.99` to `73.66 tok/s` (`K=2`, `53/84` accepted, `1.67x`) and math from `43.67` to `70.65 tok/s` (`K=2`, `35/56` accepted, `1.62x`).

   On `Qwen3.5-4B` NF4 (`4.13` to `4.50 GB` VRAM), Vietnamese climbs from `72.08` to `105.30 tok/s` (`K=2`, `exact=True`), math from `73.96` to `106.30 tok/s` (`K=2`, `exact=True`), and coding from `74.27` to `121.30 tok/s` (`K=2`, `81/92` accepted, reaching `126.93 tok/s` at `K=4` with one whitespace tie-break vs vanilla). On `Qwen3.5-0.8B` FP32, `K=2` matches vanilla verbatim (`87.7` to `119.9 tok/s` coding, `85.8` to `88.9 tok/s` Vietnamese, `88.2` to `109.0 tok/s` math). In NF4 on `0.8B`, BF16 TensorCore verify rounding can flip close argmax tokens, so prefer FP32 on `0.8B` when exact parity matters. Two-turn `swage chat Qwen3.5-4B --speculative mtp` recalls `7419` at `103.6 tok/s` (`2.00/2` accepted).

   Native `Qwen 3.5` Dense QLoRA supports all ten linear targets (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, and `out_proj`) with PEFT save and `--adapter` reload on `generate` and `chat`. On `Qwen3.5-4B` NF4 (`rank=8`, `15.24M` parameters, `5,732 MiB` peak VRAM, 24 train / 8 valid JSON rows, 3 epochs), `valid_loss` drops from `0.9940` to `0.1123` in `72.92s` (`33.9 tok/s`). Reloading `best/` with `--speculative mtp` emits the exact target JSON at `93.7 tok/s` decode (`22/24` accepted, `2.83 tok/verify`, `4,376 MiB` VRAM). On `Qwen3.5-9B` NF4 (`rank=8`, `qv`, `host_embeddings=true`, 6 rows, 1 epoch), `valid_loss` drops from `1.0073` to `0.3039` in `8.12s` (`25.3 tok/s`, `8,366 MiB` peak VRAM).

   `swage grpo` on `Qwen3.5-4B` NF4 reuses one frozen base for policy and reference log-probs alongside built-in `mtp.*` rollouts (`--draft-tokens 0` disables MTP). We ran a 40 train / 20 valid arithmetic task (`rank=8`, `all`, `10` steps, `9` optimizer updates, `5,612 MiB` peak VRAM, `111.67s`). Greedy held-out pass rate rises from `8/20` (`40.0%`) to `15/20` (`75.0%`) at step 5 (`11/20` at step 10). MTP `K=2` rollouts run at `59.09 tok/s` (`2.70 tok/verify`) vs `48.74 tok/s` without MTP (`1.21x`), and reloading `best/` solves a held-out prompt at `73.2 tok/s` (`7/8` accepted, `4,307 MiB` VRAM). On longer 2-line reasoning rollouts, MTP `K=2` reaches `66.57 tok/s` vs `48.50 tok/s` without MTP (`1.37x`).

8. Serve long-context RLM loops with host-RAM prefix caching and train multi-turn masked GRPO agents on one 12 GB GPU.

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

   We ran a controlled 3-way eval on `Qwen3.5-4B` NF4 (`RTX 3060 12 GB`, 20 held-out noisy log aggregation tasks, greedy `temperature=0.0`). Training used 16 multi-turn masked GRPO updates (`8,126 MiB` peak VRAM, zero Python runtime inside `swage`).

   | Setup | Pass / N | Accuracy | Wilson 95% CI | Completion tokens | Wall time (s) | Cache ratio |
   | --- | ---: | ---: | --- | ---: | ---: | ---: |
   | Direct 4B (`length=4608`, `max_tokens=1024`) | 0/20 | 0.0% | `[0.000, 0.161]` | 20,480 | 453.3 | 0.0% |
   | Pre-GRPO RLM 4B (`max_turns=3`, `max_turn_tokens=512`) | 1/20 | 5.0% | `[0.009, 0.236]` | 21,386 | 276.5 | 45.1% |
   | Post-GRPO RLM 4B (`best/` via `swage serve`) | 14/20 | 70.0% | `[0.481, 0.855]` | 7,265 | 106.2 | 42.4% |

   All 20 Direct 4B runs hit the 1,024-token output limit. Post-GRPO RLM beats Pre-GRPO RLM with exact paired McNemar `p = 0.000244` (`13` wins, `0` losses). It cuts completion tokens by 66% and runs `2.60x` faster than Pre-GRPO RLM (`4.27x` faster than Direct 4B).

   Ragged batched multi-turn GRPO rollouts (`B=4`) run at `135.56 tok/s` vs `72.75 tok/s` for sequential MTP (`K=2`) rollouts (`1.863x`). Peak VRAM increases by `61 MiB` (`8,241` vs `8,180 MiB`), and all 20 greedy validation turns match sequential output verbatim. `swage serve` defaults to BF16 `lm_head` when `--adapter` is set. Pass `--quantize-lm-head` to force NF4 quantization for `lm_head`.

See [native/LLM.md](native/LLM.md) for checkpoint resume, manual offload flags, sequence packing, HuggingFace caching, and JSONL formatting. See [native/BENCHMARKS.md](native/BENCHMARKS.md) to reproduce the engine comparisons.

### What `swage` includes

- Single Rust binary (`swage`, ~13 MB Windows release) linked to `swage_native.dll` or `libswage_native.so` with zero Python and zero PyTorch runtime.
- Structured outputs via `llguidance` (`--json-object`, `--json-schema`, OpenAI `response_format`, `</think>` handoff, and matching controls in the web console).
- Pre-packed `swage pack` checkpoints (`swage_nf4_v1` NF4-64 inside open `safetensors` with `swage_quant_config.json`), usable directly for both QLoRA training and inference.
- Native GGUF loader supporting 15 GGML quant types (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) across `llama`, `mistral`, `qwen2`, `qwen3`, and `qwen35`. Pass local `.gguf` files or `org/repo:quant` specs across `download`, `plan`, `generate`, `chat`, `serve`, `train`, `grpo`, and `pack`.
- Monochrome Telemetry terminal progress (`indicatif` + `OSC 9;4`, `SWAGE_NO_UI=1` opt-out, `--json` on `doctor`/`plan`).
- OpenAI-compatible HTTP server (`swage serve`) with an embedded local web console at `GET /` (Chat SSE + `<think>`, read-only Runs SVG charts via `--runs-dir <dir>`, API snippets, `--no-ui` opt-out) and non-blocking `/health`, `/v1/models`, and `/v1/models/{id}`. It supports SSE completions, `response_format`, `--max-queue` (`503`), Bearer auth, CORS, and dual `<tool_call>` formats. It also supports host-RAM prefix caching (`--prefix-cache-slots`), `Qwen 3.5` micro-batching (`--max-batch-size`), and BF16 `lm_head` defaults with `--adapter`.
- Native 4-bit QLoRA (NF4-64) with BF16 compute and exact BF16 scales.
- Configurable LoRA targets (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, or presets `qv`, `attn`, `mlp`, `all`) and `--alpha`.
- Automatic `--fit` planning, async checkpoint offload, streamed embeddings, RAM-prefetched frozen NF4 layers, and automatic cuBLASLt `--tune` (`--no-tune` opt-out).
- Optional `--pack` SFT sequence packing with block-diagonal FlashAttention, RoPE position resets, and `--target-tokens-per-step` dynamic accumulation.
- Single-GPU `--dpo` alignment (`--beta`, `prompt`/`chosen`/`rejected` JSONL) reusing one frozen base model as the reference.
- Native single-GPU on-policy `swage grpo` RL (`math`, `json`, `exact`, `contains`, `cmd`, and `http` verifiers, PPO clip, Schulman KL, DAPO-style `--resample-max-tries`, multi-turn masked `--env-url` and `--env-cmd` rollouts, DFlash rollouts, and ragged-batched `Qwen 3.5` rollouts) reusing the same Marlin NF4 base.
- Native `Qwen 3.5` Dense hybrid engine (`0.8B` to `9B`). It supports QLoRA SFT, `--pack`, `--target-tokens-per-step`, `--dpo`, `--diloco`, `--resume`, GRPO with `--speculative mtp`, and PEFT `--adapter` reload.
- `mistral` model support when `--length` fits inside `sliding_window` (no new kernels required).
- Streaming DiLoCo (`swage coordinator` and `--diloco`) for asynchronous multi-machine training over LAN or Tailscale with BF16 fragment transfers and background I/O overlap.
- Native KV-cache `generate` and multi-turn `chat` with fused `nf4::gemv` decode, live token streaming, `--chat`, `--system`, and `--no-think`.
- Speculative decoding with `--speculative suffix`, `--draft-model`, or native `DFlash` NF4+Marlin draft models, adaptive fallback, and `--draft-adapter` LoRA loading.
- Native single-GPU DFlash LoRA co-adaptation via `swage train-draft` (block-diffusion objective, exponential slot weighting, and best-valid checkpointing).
- Built-in chat templates (`chatml`, `llama3`, `llama2`, `plain`) for `messages` JSONL with assistant-only masking, `--no-think` SFT alignment, and Llama 3.x multi-EOS.
- Direct HuggingFace Hub safetensors download and caching with HTTP `Range` resume and LFS SHA-256 verification.
- Mid-epoch stop and resume with token-weighted gradient accumulation, gradient clipping, warmup, and linear decay.

## Python wheel (`swage-cuda`)

If you prefer a Python CLI without PyTorch, install `swage-cuda`. It requires Python 3.11+, a local CUDA Toolkit (`nvcc` and cuBLAS), and Visual Studio x64 C++ tools on Windows.

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
swage-cuda doctor
```

`swage-cuda` exposes the same `doctor`, `download`, `plan`, `train`, `coordinator`, and `generate` commands as the `swage` Rust binary.

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 (`swage` / `swage-cuda`) | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K QLoRA, Qwen2.5-14B short run, Qwen3-1.7B parity |
| Linux x64 (`swage` / `swage-cuda`) | Ubuntu 24.04.1, CUDA 12.8, NVIDIA L4 (`sm_89`), `58/58` Rust GPU tests, `Qwen3.5-0.8B` NF4/MTP/SFT verified |
| macOS Apple Silicon (`swage-train`) | CPU and MPS tabular training, head fine-tuning, restart, and prediction on an M5 |
| Ubuntu x64 and ARM64 (`swage-train`) | CPU training, checkpoint restart, export, and prediction |

This release uses one GPU per worker process. Use `swage coordinator` and `--diloco` to connect multiple machines asynchronously over LAN or Tailscale.

## Verify from a checkout

Build the CUDA shared library and Rust binary:

```sh
pwsh -NoProfile -File native/build.ps1 -Arch sm_86 -Vendor
cargo build --release --manifest-path rust/Cargo.toml
```

On Linux, build with `bash native/build.sh --arch sm_80,sm_86,sm_89,compute_89` before `cargo build --release`.

Run the Rust and native CUDA test suites (GPU required for kernel tests):

```sh
cargo test --manifest-path rust/Cargo.toml
uv run --no-project --python 3.13 --with-requirements native/requirements-lm.txt --with setuptools python -m unittest discover -s native -v
```

Run the PyTorch trainer tests with `pip install .` and `python -m unittest discover -s tests`.

## PyTorch trainer (`swage-train`)

The [v0.3.0 release wheel](https://github.com/codepawl/swage/releases/tag/v0.3.0) provides `swage-train` for custom PyTorch models, CSV classification, and Apple Silicon MPS.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

Install it into an existing project with `uv add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl` and run `swage doctor`.

### Python API

Use `Trainer` for epochs, validation, checkpointing, and early stopping on custom PyTorch models:

```python
import torch
from torch.utils.data import TensorDataset
from swage import Config, Trainer, seed_all

seed_all(42)
x = torch.randn(320, 8)
y = (x[:, 0] + x[:, 1] > 0).long()
model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
trainer = Trainer(model, Config(epochs=4, batch_size=16, accumulation=2, device="cpu"))
result = trainer.fit(TensorDataset(x[:256], y[:256]), TensorDataset(x[256:], y[256:]), "runs/example", run_id="demo-v1")
print(result["best_epoch"], trainer.evaluate(TensorDataset(x[256:], y[256:])))
```

`swage-train` also includes `Loop` and `Replay` for fixed-shape CUDA graphs, plus `restore_step`/`save_step` checkpoints. It runs CSV recipes (`swage train train.json`) and PEFT/Transformers training via `swage-train[nlp]`.
