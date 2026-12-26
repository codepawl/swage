<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-logo-light.png">
    <img alt="swage" src="assets/swage-logo-light.png" height="60">
  </picture>
</h1>

<h3 align="center">Train, run GRPO RL, and serve language models on consumer NVIDIA GPUs.</h3>

<p align="center">
  <a href="#install">Install</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="#python">Python</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="native/LLM.md">CLI Guide</a> |
  <a href="README.vi.md">Tiếng Việt</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-cli-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-cli-light.png">
    <img alt="Real swage CLI doctor, plan --fit, and training output on NVIDIA GPU" src="assets/swage-cli-light.png" width="880">
  </picture>
</p>

`swage` is an open-source training and inference CLI built in Rust and native CUDA (`swage_native.dll` or `libswage_native.so`). It supports Llama, Mistral (`mistral3`/`ministral3`), Phi (`phi3`), Gemma (`gemma3`/`gemma4`), `gemma-embedding`, `modern-bert`/`bert`, Qwen2, Qwen3, `Qwen 3.5` Dense/MoE, `qwen3_moe`, and `gpt_oss` on consumer NVIDIA GPUs with zero Python, PyTorch, or NCCL runtime.

## Install

Requires an NVIDIA Ampere or newer GPU (`sm_80..sm_120`). Missing `cublas` and `cublasLt` runtime wheels are fetched automatically from PyPI on first run (set `SWAGE_NO_AUTO_CUDA=1` or `HF_HUB_OFFLINE=1` to disable).

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.ps1 | iex
```

### Linux x64

```sh
curl -fsSL https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.sh | sh
```

### Python (`swage-ai`, no PyTorch or `nvcc`)

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=python"
```

Prebuilt release wheels bundle the native binary and CUDA library directly inside `site-packages`. The pure package downloads and verifies the matching GitHub Release bundle on first run.

| Option | Target | Notes |
| --- | --- | --- |
| [Windows x64 zip](https://github.com/codepawl/swage/releases/latest) | Windows x64 | Standalone `swage.exe` and `swage_native.dll` |
| [Linux x64 tar.gz](https://github.com/codepawl/swage/releases/latest) | Linux x86_64 | Standalone `swage` and `libswage_native.so` |
| [SKILL.md](skills/use-swage/SKILL.md) | AI agents | CLI and parameter reference for coding agents |

## Quickstart

1. Verify CUDA and confirm zero Python or PyTorch runtime.

   ```sh
   swage doctor
   ```

   It prints `"ok": true`, `"torch_imported": false`, and `"python_runtime": false`.

2. Start an interactive terminal chat or launch the headless OpenAI/Anthropic-compatible server.

   ```sh
   swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think --port 8080
   ```

   `swage serve` exposes `/v1` API endpoints and returns server discovery JSON at `GET /`. For a full desktop or web chat UI (multi-thread, code highlighting, diffs, and tools), connect [Batten](https://github.com/codepawl/batten) (`templates/providers/swage-local.toml`) or any OpenAI/Anthropic client such as Open WebUI, Cursor, or Codex.

3. Check VRAM usage, run QLoRA training, and test the exported adapter.

   ```sh
   swage plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all --rank 4 --targets all --length 8192 --lr 0.0001 --fit
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   `swage plan` downloads only `config.json`. Add `--pack --target-tokens-per-step 8192` for short SFT rows.

4. Run on-policy GRPO RL with built-in verifiers (`math`, `json`, `exact`, `contains`).

   ```sh
   swage grpo Qwen/Qwen3.5-4B data/math_train.jsonl runs/qwen35-grpo --valid data/math_valid.jsonl --verifier math --fit --chat --no-think
   ```

   `swage grpo` reuses one frozen NF4 base model for both policy and reference log-probs.

See [native/LLM.md](native/LLM.md) for resume flags, GGUF loading, DPO, DiLoCo, multi-turn RLM environments, and JSONL formats.

## Python

Install `swage-ai` above, then call the native engine or wrap `swage serve` from Python:

```python
import swage_ai

print(swage_ai.doctor())
print(swage_ai.plan("Qwen/Qwen2.5-7B", length=8192, rank=4))
result = swage_ai.generate("Qwen/Qwen3.5-4B", "Compute 17 * 23.", speculative="mtp", max_new_tokens=16)
print(result["completion"], result.get("decode_tokens_per_second"))

with swage_ai.Server("Qwen/Qwen3.5-4B", speculative="mtp", no_think=True, port=8080) as server:
    # Connect any OpenAI client to server.base_url ("http://127.0.0.1:8080/v1")
    print(server.health())
```

The `Server` context manager polls `/health` on start and terminates the child process on exit.

## Benchmarks

All numbers below ran on one RTX 3060 12 GB. Full tables (including `2x NVIDIA L4 24 GB` runs), caveats, and reproduction scripts live in [SWAGE-BENCH.md](SWAGE-BENCH.md) and [native/BENCHMARKS.md](native/BENCHMARKS.md).

### Training and RL (`swage` vs Unsloth / TRL)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-bench-train-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-bench-train-light.png">
    <img alt="Training and RL head-to-head benchmarks: swage vs Unsloth and TRL on RTX 3060 12 GB" src="assets/swage-bench-train-light.png" width="880">
  </picture>
</p>

### 8K QLoRA (`Qwen2.5-7B`, 2.10M Vietnamese Wikipedia tokens per seed)

| Seeds | Trainer | Tokens/s | Wall (s) | Peak VRAM (GB) | Peak RAM (GB) | Test loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

These 8K runs used the Windows `-Vendor` build with cuDNN attention and streamed embeddings. The standard release library uses native FlashAttention only.

### Inference and speculative decoding (`swage` vs `llama.cpp`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-bench-infer-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-bench-infer-light.png">
    <img alt="Inference head-to-head benchmarks: swage NF4-64 vs llama.cpp b13604 Q4_K_M on Qwen3-8B DFlash-b16, RTX 3060 12 GB" src="assets/swage-bench-infer-light.png" width="880">
  </picture>
</p>

### Inference, speculative decoding, and RL highlights

| Workload | Result | Notes |
| --- | --- | --- |
| `Qwen3-8B` + `DFlash-b16` (`K=15`) | 294.74 tok/s (`json`) | Exact greedy match, `5.08x` vanilla |
| `Qwen3.5-9B` + built-in MTP (`K=3`) | 102.24 tok/s (`code`) | `12/12` exact match, `2.26x` vanilla |
| `Qwen3-8B` GRPO math (`16` steps) | `13/20` to `20/20` valid | `9,899 MiB` VRAM, `134.81 tok/s` rollouts |
| `Qwen3.5-4B` multi-turn RLM GRPO | `1/20` to `14/20` (`70%`) | `p = 0.000244`, `2.60x` faster than Pre-GRPO |
| `Qwen3.5-4B` ragged batched GRPO (`B=4`) | 135.56 tok/s | `1.863x` vs sequential MTP, `+61 MiB` VRAM |

## Features

### Inference and serving

- OpenAI-compatible HTTP server (`swage serve`) with streaming SSE, Bearer auth (`--allow-unauthenticated` required to bind non-loopback hosts without `--api-key`), opt-in CORS (`--cors-origin`), `--max-queue`, tool calls, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, and Prometheus `/metrics`.
- Headless `GET /` JSON discovery listing API routes and client links ([Batten](https://github.com/codepawl/batten) `templates/providers/swage-local.toml` or any OpenAI/Anthropic client). Use `swage chat` for quick terminal chat and `--tensorboard-dir` / `--wandb-project` for live training curves.
- Speculative decoding via `--speculative mtp` (`Qwen 3.5`), `DFlash` NF4+Marlin, `--draft-model`, or `--speculative suffix`.
- Structured outputs through `llguidance` (`json_object`, `json_schema`, `regex`, and Lark `grammar`), plus `min_p`, presence/frequency penalties, `logprobs`, and `n > 1`.
- `--kv-cache-quant q8_0`, PagedAttention GPU Radix block pool (`--paged-kv-pages`), RAM + disk-persisted prefix cache (`SWAGEKV1`, `--prefix-cache-dir`), live per-request Multi-LoRA swapping (`--adapter-spec`, `--adapters-dir`), JIT multi-model router (`--models-dir`, `--keep-alive`), `minijinja` templates (`--chat-template jinja`), and GPU-backed `SigLIP`/`Qwen3.5-VL` `mmproj` vision towers (`--mmproj`).

### Training and RL

- Native 4-bit QLoRA (NF4-64) with BF16 compute, selectable LoRA targets, `--rslora`, `--optim adamw8bit`, `--qat int4|fp8`, `--lr-schedule linear|cosine|wsd`, `--pack` sequence packing, `--dpo`, and MoE QLoRA/GRPO backward (`--n-cpu-moe` hybrid CPU+GPU inference).
- On-policy `swage grpo` with `grpo`/`dr_grpo`/`dapo`/`cispo`, GSPO (`--is-level sequence`), `math`, `json`, `exact`, `contains`, `cmd`, and `http` concurrent verifiers, multi-turn masked environments, and `swage train-draft`.
- Zero-NCCL multi-GPU support via `--device <id>`, `swage train --devices 0,1 --sync-mode diloco|exact-ddp`, `swage plan --devices 0,1 --tensor-split ...`, and LAN/Tailscale Streaming DiLoCo (`swage coordinator` and `--diloco`).
- Native `swage merge` (including Phi-3 fused `qkv_proj`/`gate_up_proj`) and `swage export-gguf` (`f16`, `q8_0`, `q4_k_m`).
- Zero-Python TensorBoard TFRecord and W&B telemetry (`--tensorboard-dir`, `--wandb-project`, `--wandb-run`).

### Formats and memory

- Direct HuggingFace Hub download with HTTP `Range` resume and LFS SHA-256 verification.
- Native GGUF loader (16 quant types including `MXFP4` type 39, split multi-part shards, native CUDA GEMV for `Q4_K`/`Q6_K`/`Q8_0`) across `llama`, `mistral`, `mistral3`, `phi3`, `gemma3`, `gemma4`, `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3moe`, and `gptoss`, plus `org/repo:quant` specs.
- Pre-packed `swage pack` checkpoints (`swage_nf4_v1` inside `safetensors`) for both training and inference.
- Automatic `--fit` planning, async checkpoint offload, streamed embeddings, RAM-prefetched frozen layers, and cuBLASLt tuning.

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K, Qwen2.5-14B, Qwen3-8B, `Qwen 3.5` (`0.8B` to `27B`, `35B-A3B`) |
| Linux x64 | Ubuntu 22.04/24.04, CUDA 12.4/12.8, `2x NVIDIA L4 24 GB` (`sm_89`), `150/150` Rust GPU tests, P2P `peer_access`, `exact-ddp`/`diloco`, `Qwen3.5-27B` resident |

Scales from one consumer NVIDIA GPU to multi-GPU rigs (`--devices 0,1 --sync-mode diloco|exact-ddp`, `swage plan --devices 0,1`) and LAN/Tailscale DiLoCo (`swage coordinator --token <secret>`). Turing `sm_75`, Apple Metal, and AMD ROCm are outside this CUDA Ampere+ scope.

## Glossary

- `NF4-64`: 4-bit NormalFloat weight quantization with a scale every 64 elements.
- `MTP`: Multi-Token Prediction heads built into `Qwen 3.5` checkpoints for speculative decoding.
- `DFlash`: External draft model decoding with parallel block verification.
- `rsLoRA`: Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`) for higher ranks.
- `DiLoCo`: Distributed Low-Communication training syncing fragments across GPUs or machines without NCCL.
- `sm_86` / `sm_89`: NVIDIA CUDA compute architectures (Ampere RTX 30xx / Ada RTX 40xx and L4).
- `-Vendor`: Optional Windows build flag enabling cuDNN and CUTLASS attention kernels alongside native FlashAttention.

## Build from source

Build the CUDA library and Rust binary on Windows. PowerShell 7 (`pwsh`) is recommended, or use Windows PowerShell 5.1. Pick `-Arch sm_86` for RTX 30xx or `-Arch sm_89` for RTX 40xx:

```powershell
pwsh -NoProfile -File native/build.ps1 -Arch sm_86 -Vendor
cargo build --release --manifest-path rust/Cargo.toml
```

On Linux, run `bash native/build.sh --arch sm_80,sm_86,sm_89,compute_89` before `cargo build --release --manifest-path rust/Cargo.toml`.

Build the bundled `swage-ai` wheel from local binaries:

```sh
python python/build_wheel.py --platform win_amd64 --bin rust/target/release/swage.exe --lib build/native/swage_native.dll --out dist
```

Run tests:

```sh
cargo test --manifest-path rust/Cargo.toml
python -m unittest discover -s python/tests -v
```

## Legacy packages

<details>
<summary>Older Python CLIs (<code>swage-cuda</code> and PyTorch <code>swage-train</code>)</summary>

`swage-cuda` (requires local `nvcc` and Visual Studio C++ tools on Windows) lives under `native/`:

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

`swage-train` (`v0.3.0`, removed from `main` so this repo stays zero-Python) remains available from the [v0.3.0 release](https://github.com/codepawl/swage/releases/tag/v0.3.0):

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

</details>

<!-- CODEPAWL-SPONSORS:START -->
## Sponsors

CodePawl open-source tools and datasets stay free under permissive licenses. Sponsors fund GPU compute, hardware testing, and engineering time across GitHub, Hugging Face, and web.

<p align="center">
  <a href="https://codepawl.com/sponsorship-deck.pdf">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/codepawl/.github/main/sponsors/ecosystem-sponsors-dark.svg">
      <img alt="CodePawl Ecosystem Sponsors" src="https://raw.githubusercontent.com/codepawl/.github/main/sponsors/ecosystem-sponsors.svg" width="840">
    </picture>
  </a>
</p>

Company sponsorships start at $100/month across all active CodePawl repos and 30 Hugging Face datasets. [View the sponsorship deck (PDF)](https://codepawl.com/sponsorship-deck.pdf) or [sponsor on GitHub](https://github.com/sponsors/codepawl).
<!-- CODEPAWL-SPONSORS:END -->
