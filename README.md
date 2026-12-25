<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-logo-light.png">
    <img alt="swage" src="assets/swage-logo-light.png" height="60">
  </picture>
</h1>

<h3 align="center">Train, run GRPO RL, and serve language models on one consumer GPU.</h3>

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
    <source media="(prefers-color-scheme: dark)" srcset="assets/swage-console-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/swage-console-light.png">
    <img alt="swage serve web console running Qwen3.5-4B with built-in MTP" src="assets/swage-console-light.png" width="880">
  </picture>
</p>

`swage` is an open-source training and inference CLI built in Rust and native CUDA (`swage_native.dll` or `libswage_native.so`). It supports Llama, Mistral, Qwen2, Qwen3, and `Qwen 3.5` Dense with zero Python or PyTorch runtime.

## Install

Requires an NVIDIA Ampere or newer GPU (`sm_80`, `sm_86`, or `sm_89`) and the CUDA runtime (`cublas` and `cublasLt`).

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

2. Start an interactive chat or launch the OpenAI-compatible server with the built-in web UI.

   ```sh
   swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
   swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think --port 8080
   ```

   `swage serve` hosts the chat UI at `http://127.0.0.1:8080/` and OpenAI endpoints under `/v1`.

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

All numbers below ran on one RTX 3060 12 GB. Full tables, caveats, and reproduction scripts live in [SWAGE-BENCH.md](SWAGE-BENCH.md) and [native/BENCHMARKS.md](native/BENCHMARKS.md).

### 8K QLoRA (`Qwen2.5-7B`, 2.10M Vietnamese Wikipedia tokens per seed)

| Seeds | Trainer | Tokens/s | Wall (s) | Peak VRAM (GB) | Peak RAM (GB) | Test loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

These 8K runs used the Windows `-Vendor` build with cuDNN attention and streamed embeddings. The standard release library uses native FlashAttention only.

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

- OpenAI-compatible HTTP server (`swage serve`) with streaming SSE, Bearer auth, CORS, `--max-queue`, and tool calls.
- Embedded web console at `GET /` with chat streaming, `<think>` blocks, and read-only `--runs-dir` charts (`--no-ui` disables it).
- Speculative decoding via `--speculative mtp` (`Qwen 3.5`), `DFlash` NF4+Marlin, `--draft-model`, or `--speculative suffix`.
- Structured JSON output through `llguidance` (`--json-object`, `--json-schema`, OpenAI `response_format`).
- Host-RAM prefix cache (`--prefix-cache-slots`), `Qwen 3.5` micro-batching (`--max-batch-size`), and BF16 `lm_head` defaults with `--adapter`.

### Training and RL

- Native 4-bit QLoRA (NF4-64) with BF16 compute, selectable LoRA targets, `--pack` sequence packing, and `--dpo`.
- Single-GPU on-policy `swage grpo` with `math`, `json`, `exact`, `contains`, `cmd`, and `http` verifiers.
- Multi-turn masked GRPO environments (`--env-url`, `--env-cmd`), DAPO-style `--resample-max-tries`, and `swage train-draft`.
- Streaming DiLoCo (`swage coordinator` and `--diloco`) for asynchronous training across machines over LAN or Tailscale.

### Formats and memory

- Direct HuggingFace Hub download with HTTP `Range` resume and LFS SHA-256 verification.
- Native GGUF loader (15 quant types) across `llama`, `mistral`, `qwen2`, `qwen3`, and `qwen35`, plus `org/repo:quant` specs.
- Pre-packed `swage pack` checkpoints (`swage_nf4_v1` inside `safetensors`) for both training and inference.
- Automatic `--fit` planning, async checkpoint offload, streamed embeddings, RAM-prefetched frozen layers, and cuBLASLt tuning.

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K, Qwen2.5-14B, Qwen3-8B, `Qwen 3.5` (`0.8B` to `27B`) |
| Linux x64 | Ubuntu 24.04.1, CUDA 12.8, NVIDIA L4 (`sm_89`), `Qwen3.5-0.8B` NF4/MTP/SFT verified |
| macOS Apple Silicon (`swage-train`) | Legacy PyTorch tabular training on CPU and MPS |
| Ubuntu x64 and ARM64 (`swage-train`) | Legacy PyTorch CPU training |

Each worker process uses one GPU. Use `swage coordinator` and `--diloco` to connect multiple machines.

## Build from source

Build the CUDA library and Rust binary on Windows:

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

`swage-train` (`v0.3.0`, PyTorch custom model trainer and CSV recipes) is available from the [v0.3.0 release](https://github.com/codepawl/swage/releases/tag/v0.3.0):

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
