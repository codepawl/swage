# Train and test language models with swage-cuda

Use `swage-cuda` to fine-tune Llama, Qwen2, and Qwen3-1.7B models on NVIDIA GPUs without PyTorch. It downloads safetensors checkpoints directly, plans memory for your GPU and RAM, trains LoRA or 4-bit QLoRA adapters, and runs greedy or sampled prompt checks.

[Install](#install-swage-cuda) | [QLoRA](#native-4-bit-qlora) | [Resume](#stop-and-resume-inside-an-epoch) | [Benchmarks](../SWAGE-BENCH.md) | [Reproduce](BENCHMARKS.md)

## Requirements

The current preview runs on one NVIDIA GPU per training run.

- Windows x64: verified on an RTX 3060 12 GB with CUDA Toolkit 13.5 and Python 3.13.
- Linux x64: build path and CPU CI workflow are in place. End-to-end GPU testing is pending.
- Supported models: bias-free Llama, Qwen2 with Q/K/V biases, and Qwen3-1.7B with per-head RMSNorm before RoPE.
- Weight formats: local `model.safetensors`, sharded `model.safetensors.index.json`, or a HuggingFace repo ID.

Sliding-window attention, scaled RoPE, Qwen3.5, GGUF, prequantized checkpoints, and distributed training are outside this preview.

## Install swage-cuda

Use Python 3.11 or later and a local CUDA Toolkit with `nvcc` and cuBLAS. On Windows, install Visual Studio x64 C++ tools, Git, and PowerShell 7.

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

The installer detects your GPU architecture via `nvidia-smi` when `SWAGE_CUDA_ARCH` is unset. Set `SWAGE_CUDA_ARCH=sm_86` (or `sm_80,sm_89` on Linux) to target specific GPUs. Set `CUDA_PATH` on Windows or `CUDA_HOME` on Linux if `nvcc` is outside `PATH`.

To build from a checkout instead:

- Windows: `pwsh -NoProfile -File native/build.ps1 -Arch sm_86` (add `-Vendor` for cuDNN and CUTLASS attention).
- Linux: `bash native/build.sh --arch sm_86`.

The standard wheel includes native FlashAttention only. The published 8K RTX 3060 benchmarks used the Windows `-Vendor` build with cuDNN attention.

Verify the installation with `doctor`:

```sh
swage-cuda doctor
```

Check that the JSON output reports `"ok": true`, `"step": 1`, and `"torch_imported": false`.

## Native 4-bit QLoRA

Use `--fit` to pick the fastest NF4 configuration that fits your free VRAM and RAM. You can pass either a local directory or a HuggingFace repo ID.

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

3. Test the trained adapter directly without PyTorch.

   ```sh
   swage-cuda generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   Pass `--temperature 0.7 --top-k 40 --top-p 0.95` for sampling. Pass `--json` to inspect token count, speed, and `"torch_imported": false`. Current generation has no KV cache and recomputes the prefix on each step.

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
