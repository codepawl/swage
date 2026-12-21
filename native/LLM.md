# Train and test language models with `swage` and `swage-cuda`

Use the standalone Rust `swage` binary (or the Python `swage-cuda` CLI) to fine-tune Llama, Qwen2, and Qwen3-1.7B models on NVIDIA GPUs without PyTorch. It downloads safetensors checkpoints directly, plans memory for your GPU and RAM, trains LoRA or 4-bit QLoRA adapters, and runs KV-cached prompt generation.

[Install](#install-swage-and-swage-cuda) | [QLoRA](#native-4-bit-qlora) | [Packing](#sequence-packing) | [DPO](#single-gpu-dpo) | [Resume](#stop-and-resume-inside-an-epoch) | [Benchmarks](../SWAGE-BENCH.md) | [Reproduce](BENCHMARKS.md)

## Requirements

The current preview runs on one NVIDIA GPU per training run.

- Windows x64: verified on an RTX 3060 12 GB with CUDA Toolkit 13.5 and Python 3.13.
- Linux x64: build path and CPU CI workflow are in place. End-to-end GPU testing is pending.
- Supported models: bias-free Llama, Qwen2 with Q/K/V biases, and Qwen3-1.7B with per-head RMSNorm before RoPE.
- Weight formats: local `model.safetensors`, sharded `model.safetensors.index.json`, or a HuggingFace repo ID.

Sliding-window attention, scaled RoPE, Qwen3.5, GGUF, prequantized checkpoints, and distributed training are outside this preview.

## Install `swage` and `swage-cuda`

For the zero-Python `swage` binary, download the platform bundle from GitHub Releases (`swage-windows-x64.zip` or `swage-linux-x64.tar.gz`) and keep `swage` next to `swage_native.dll` or `libswage_native.so`. To build the Rust binary from source after building the CUDA library:

```sh
cargo build --release --manifest-path rust/Cargo.toml
```

For the Python `swage-cuda` CLI, use Python 3.11 or later and a local CUDA Toolkit with `nvcc` and cuBLAS. On Windows, install Visual Studio x64 C++ tools, Git, and PowerShell 7.

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

The installer detects your GPU architecture via `nvidia-smi` when `SWAGE_CUDA_ARCH` is unset. Set `SWAGE_CUDA_ARCH=sm_86` (or `sm_80,sm_86,sm_89,compute_89` for multi-arch with PTX fallback) to target specific GPUs. Set `CUDA_PATH` on Windows or `CUDA_HOME` on Linux if `nvcc` is outside `PATH`.

To build from a checkout instead:

- Windows: `pwsh -NoProfile -File native/build.ps1 -Arch sm_86` (add `-Vendor` for cuDNN and CUTLASS attention, accepts comma-separated `sm_XX` and `compute_XX`).
- Linux: `bash native/build.sh --arch sm_86` (accepts comma-separated `sm_XX` and `compute_XX`).

The standard wheel and release bundles include native FlashAttention only. The published 8K RTX 3060 benchmarks used the Windows `-Vendor` build with cuDNN attention.

Verify the installation with `doctor`:

```sh
swage doctor
```

Check that the JSON output reports `"ok": true`, `"step": 1`, `"torch_imported": false`, and `"python_runtime": false` (with `swage`).

## Native 4-bit QLoRA

Use `--fit` to pick the fastest NF4 configuration that fits your free VRAM and RAM. When free VRAM headroom exists, `--fit` automatically lowers `checkpoint_layers` to skip recompute on later layers. You can pass either a local directory or a HuggingFace repo ID.

1. Inspect the memory plan. For a repo ID, `plan` fetches only `config.json`.

   ```sh
   swage-cuda plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

   Check `fits`, `budget_bytes`, `total_host_bytes`, and `recommended` in the JSON output.

2. Train an adapter. Pass `--fit` to apply the same automatic offload settings.

   ```sh
   swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --batch 1 --lr 0.0001 --fit
   ```

   `train` downloads and caches only safetensors weights when given a repo ID. Set `HF_TOKEN` for gated models, `HF_HUB_OFFLINE=1` for cached offline runs, or `--cache-dir` to choose a custom cache folder.

   Pass `--no-tune` if you want to skip automatic cuBLASLt profiling under `--fit` (or to resume an older `--fit` checkpoint saved before auto-tuning became default).

3. Test the trained adapter directly without PyTorch.

   ```sh
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   Output streams token by token and uses KV-cache prefill plus fused `nf4::gemv` single-token decode. Pass `--temperature 0.7 --top-k 40 --top-p 0.95` for sampling. Pass `--json` to inspect `prefill_seconds`, `decode_seconds`, `decode_tokens_per_second`, `kv_cache`, and `"torch_imported": false`.

## Sequence packing

Pass `--pack` to pack multiple short SFT sequences into one fixed-length row using deterministic Best-Fit Decreasing. It resets RoPE positions per document, isolates attention with block-diagonal tile skipping in native FlashAttention, and stays OFF by default.

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-packed \
  --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 \
  --fit --pack --target-tokens-per-step 8192
```

Use `--target-tokens-per-step N` to accumulate microbatches until reaching at least `N` supervised tokens per optimizer step. Do not combine `--target-tokens-per-step` with `--accumulate-steps` greater than 1. When `--pack` is off and rows average `<= 0.6 * length`, `swage` prints a hint on stderr suggesting `--pack`.

`--pack` requires the `native` or `auto` attention backend (it rejects `--backend cudnn` and `--backend cutlass`). Checkpoints record `pack: true` and `target_tokens_per_step` in the signature so resume stays strict.

## Single-GPU DPO

Pass `--dpo` to align a LoRA adapter with Direct Preference Optimization on one GPU. `swage` toggles `lora_enabled` off on the same frozen NF4 base model to compute reference log-probabilities once before training, avoiding a second base copy in VRAM.

Provide UTF-8 JSONL rows with `prompt`, `chosen`, and `rejected` strings:

```jsonl
{"prompt":"What color is the sky?\nAnswer:", "chosen":" Blue.", "rejected":" Green."}
```

Run DPO training with `--beta` (KL penalty, default `0.1`) and `--accumulate-steps` for larger preference groups:

```sh
swage train Qwen/Qwen2.5-7B data/dpo_train.jsonl data/dpo_valid.jsonl runs/qwen-dpo \
  --dpo --beta 0.1 --rank 4 --alpha 8 --targets all --length 4096 \
  --accumulate-steps 4 --lr 0.00001 --fit
```

`--dpo` requires `--batch 1`, positive `--rank`, and a pretrained base. It does not combine with `--pack` or `--target-tokens-per-step`. Metrics report `train_loss`, `train_reward_acc`, `train_margin`, `valid_loss`, `valid_reward_acc`, and `valid_margin`.

## Streaming DiLoCo over LAN or Tailscale

Connect multiple machines without NVLink or InfiniBand using `swage coordinator` (or `swage-cuda coordinator`) and `--diloco`. The coordinator runs pure CPU HTTP/1.1 with Outer Nesterov Momentum, so it can live on a laptop, Mac, or VPS. Workers and coordinators in Rust and Python share the exact same wire protocol, so you can mix them freely.

Start the coordinator:

```sh
swage coordinator --bind 0.0.0.0:7842 --workers 2 --fragments 4 \
  --outer-lr 0.7 --outer-momentum 0.9
```

Start each worker pointing at the coordinator LAN or Tailscale address (each worker automatically gets a disjoint data shard):

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/node-0 \
  --rank 16 --targets all --length 4096 --lr 0.0001 --fit \
  --diloco http://100.76.186.78:7842 --diloco-sync-every 50 --diloco-fragments 4
```

Key flags:

| Flag | Effect |
| --- | --- |
| `--diloco-sync-every N` | Full LoRA synchronization cycle length in local optimizer steps (default `50`) |
| `--diloco-fragments P` | Split trainable LoRA weights into `P` staggered fragments (default `4`) |
| `--diloco-alpha A` | Blend weight when applying overlapped global fragment updates (default `0.5`) |
| `--diloco-quant bf16\|fp32` | Wire precision (`bf16` cuts bandwidth 2x, default `bf16`) |
| `--diloco-no-overlap` | Block steps until sync completes (useful for benchmarking) |
| `--diloco-token` / `SWAGE_DILOCO_TOKEN` | Optional shared secret header (`X-Swage-Token`) |
| `--shard-index` / `--shard-count` | Override automatic coordinator shard assignment |
| `--quorum Q` / `--staleness-decay D` | Coordinator options for synchronous quorum rounds or staleness weighting |

`--diloco` supports SFT, packed SFT, and `--dpo`. Workers must use matching model dimensions, `length`, `batch`, `rank`, `targets`, and `alpha` (verified via SHA-256 fingerprint). Combining `--diloco` with `--resume` is not supported yet.

## Chat templates (`messages` JSONL)

`swage` and `swage-cuda` format multi-turn conversations directly with `--chat-template auto|chatml|llama3|llama2|plain` (default `auto`). Auto-detection checks `tokenizer_config.json` (downloaded automatically when available), special tokens in `tokenizer.json`, and `model_type` (`qwen2` / `qwen3` -> `chatml`, Llama 3.x -> `llama3`, `[INST]` -> `llama2`, fallback `plain`).

For SFT, pass JSONL rows containing `messages` (only `assistant` turns and their turn-end tokens receive loss):

```jsonl
{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}
```

For DPO, pass `messages`, `chosen`, and `rejected` (or `prompt` as a message list):

```jsonl
{"messages":[{"role":"user","content":"Sky color?"}],"chosen":"Blue.","rejected":"Green."}
```

For inference, pass `--chat` and optional `--system` to wrap prompts in the detected template and stop on the turn-end token or any EOS ID (including Llama 3.x arrays such as `[128001, 128009]`):

```sh
swage generate Qwen/Qwen2.5-7B "Summarize this note." \
  --adapter runs/qwen-chat/best --chat --system "Be brief." --fit
```

### LoRA targets and scaling

Use `--targets` to choose which linear layers receive adapters. The default is `qv` (`q_proj,v_proj`) with `--alpha` equal to `--rank`.

| Preset or flag | Modules |
| --- | --- |
| `qv` (default) | `q_proj`, `v_proj` |
| `attn` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| `mlp` | `gate_proj`, `up_proj`, `down_proj` |
| `all` | All seven attention and MLP projections |

You can also pass a comma-separated list such as `--targets q_proj,o_proj,down_proj`. Exported adapters follow the PEFT `adapter_model.safetensors` and `adapter_config.json` layout.

### Manual memory flags

Pass these flags to either `plan` or `train` when you want exact control instead of `--fit`:

| Flag | Effect |
| --- | --- |
| `--host-checkpoints` | Shorthand for `--checkpoint-blocks --activation-storage bf16-host` |
| `--async-checkpoints` | Overlap host checkpoint transfers on a second CUDA stream |
| `--host-embeddings` | Keep untied NF4 input embeddings in system RAM |
| `--stream-embeddings` | Read BF16 input embedding rows directly from the safetensors shard |
| `--host-layers N` | Keep the first `N` frozen NF4 blocks in pinned RAM and prefetch two slots ahead |
| `--vram-gb G` / `--ram-gb G` | Override auto-detected budgets for `--fit` |
| `--checkpoint-layers N` | Checkpoint only the first `N` layers and keep activations for the rest |
| `--no-tune` | Disable automatic cuBLASLt kernel profiling when using `--fit` |
| `--pack` | Pack multiple sequences per row with block-diagonal FlashAttention and RoPE reset |
| `--target-tokens-per-step N` | Accumulate microbatches until reaching at least `N` supervised tokens per step |
| `--nf4-cache PATH` | Reuse packed NF4 projections from a private local directory |

## Pre-download a model

Use `download` to populate the local cache before going offline:

```sh
swage-cuda download Qwen/Qwen2.5-7B --revision d149729398750b98c0af14eb82c78cfe92750796
```

The downloader uses only the Python standard library. It supports HTTP `Range` resume, verifies LFS SHA-256 checksums, and ignores unrelated `.bin` weights when safetensors files exist.

## Stop and resume inside an epoch

Save progress at an optimizer step boundary and resume later with the same inputs and flags:

```sh
swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/first \
  --rank 4 --targets all --length 512 --fit \
  --accumulate-steps 4 --max-grad-norm 1 --warmup-steps 5 --decay-steps 100 \
  --checkpoint-every 10 --stop-after 10
swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/first \
  --rank 4 --targets all --length 512 --fit \
  --accumulate-steps 4 --max-grad-norm 1 --warmup-steps 5 --decay-steps 100 \
  --checkpoint-every 10 --resume
```

Each optimizer update weights microbatches by supervised token count, clips the global norm once, and runs AdamW. Checkpoints record the shuffled data cursor, optimizer moments, learning-rate step, and input fingerprints.

## Automatic attention selection

On Windows x64, build with `native/build.ps1 -Vendor -Arch sm_86` to enable cuDNN SDPA and CUTLASS fused attention alongside the built-in kernel. Use `--backend auto` (default) to profile and cache winners in `%LOCALAPPDATA%/swage/kernels` or `$XDG_CACHE_HOME/swage/kernels`. Pass `--backend native`, `cudnn`, or `cutlass` to pin one backend.

The default workspace limit for checkpointed NF4 training is the larger of 256 MiB and the gate/up buffer. Pass `--workspace-mib` to enforce a fixed limit.

## Use your own data

Provide UTF-8 JSONL files with one object per line:

```jsonl
{"text":"Rain collected in the blue bowl."}
{"prompt":"What color was the bowl?\nAnswer:", "completion":" Blue."}
```

Text records train on next-token prediction across chunks. Prompt/completion records mask prompt and padding positions and supervise only the completion plus final EOS. Include any chat template directly in your strings.

## Run outputs

| Path | Contents |
| --- | --- |
| `metrics.json` | Epoch history with loss weighted by supervised target count |
| `last.safetensors` | Trainable tensors, AdamW moments, step, history, and input fingerprints |
| `best/` | Lowest validation loss export (PEFT adapter for LoRA, full model otherwise) |

Only optional comparison scripts and `native/check_lm_export.py` require PyTorch. See [BENCHMARKS.md](BENCHMARKS.md) to reproduce the engine comparisons and [SWAGE-BENCH.md](../SWAGE-BENCH.md) for measured results.
