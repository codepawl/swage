# swage

**Train and fine-tune language models on everyday hardware.**

swage is an open-source training framework focused on low memory, predictable speed, and reproducible evaluation. Its primary trainer, `swage-cuda`, fine-tunes Llama, Qwen2, and Qwen3-1.7B on NVIDIA GPUs with zero PyTorch dependency.

[Benchmarks](SWAGE-BENCH.md) | [CLI guide](native/LLM.md) | [Platforms](#platforms) | [Tiếng Việt](README.vi.md)

## Headline 8K QLoRA results

Qwen2.5-7B on one RTX 3060 12 GB, NF4-64, rank 4 Q/V LoRA, 256 batch-one updates at length 8,192 (2,097,152 Vietnamese Wikipedia targets per seed across four resumed segments).

| Data, LoRA seeds | Trainer | All-step tokens/s | Wall (s) | Peak VRAM (GB) | Peak RAM (GB) | Test loss (end) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | `swage-cuda` | 508.5 | 4,307.2 | 5.921 | 3.857 | 1.9169 |
| 19, 42 | Unsloth | 462.1 | 4,802.0 | 10.321 | 3.247 | 1.9176 |
| 37, 43 | `swage-cuda` | 491.1 | 4,487.5 | 5.921 | 3.857 | 1.9148 |
| 37, 43 | Unsloth | 464.5 | 4,776.5 | 10.321 | 3.247 | 1.9151 |

These runs used the Windows `-Vendor` build with cuDNN attention and streamed embeddings. The standard wheel builds native FlashAttention only. Full numbers, shared GPU memory readings, slow steps, and caveats live in [SWAGE-BENCH.md](SWAGE-BENCH.md#paired-8k-qlora-across-210m-tokens).

## Five-minute quick start (`swage-cuda`)

Requires Python 3.11+, a local CUDA Toolkit (`nvcc` and cuBLAS), and Visual Studio x64 C++ tools on Windows.

1. Install `swage-cuda` without PyTorch. The installer detects your GPU architecture automatically.

   ```sh
   uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
   ```

2. Run one NF4 update to verify CUDA and confirm PyTorch is not imported.

   ```sh
   swage-cuda doctor
   ```

3. Check the memory plan for a HuggingFace repo ID. Only `config.json` is downloaded.

   ```sh
   swage-cuda plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

4. Fine-tune all seven attention and MLP projections with automatic VRAM/RAM fitting.

   ```sh
   swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 --fit
   ```

5. Smoke-test the exported PEFT adapter directly with native CUDA.

   ```sh
   swage-cuda generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

See [native/LLM.md](native/LLM.md) for checkpoint resume, manual offload flags, HuggingFace caching, and JSONL formatting. See [native/BENCHMARKS.md](native/BENCHMARKS.md) to reproduce the engine comparisons.

### What `swage-cuda` includes

- Native 4-bit QLoRA (NF4-64) with BF16 compute, exact BF16 scales, and zero PyTorch runtime.
- Configurable LoRA targets (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, or presets `qv`, `attn`, `mlp`, `all`) and `--alpha`.
- Automatic `--fit` planning plus async checkpoint offload, streamed embeddings, and RAM-prefetched frozen NF4 layers.
- Direct HuggingFace Hub safetensors download and caching with HTTP `Range` resume and LFS SHA-256 verification.
- Mid-epoch stop/resume with token-weighted gradient accumulation, gradient clipping, warmup, and linear decay.
- Native `generate` command for quick greedy or sampled prompt checks (no KV cache yet).

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 (`swage-cuda`) | RTX 3060 12 GB, CUDA 13.5, Qwen2.5-7B 4K/8K QLoRA, Qwen2.5-14B short run, Qwen3-1.7B parity |
| Linux x64 (`swage-cuda`) | `native/build.sh` and Ubuntu 24.04 CPU/build CI added. End-to-end GPU testing is pending |
| macOS Apple Silicon (`swage-train`) | CPU and MPS tabular training, head fine-tuning, restart, and prediction on an M5 |
| Ubuntu x64 and ARM64 (`swage-train`) | CPU training, checkpoint restart, export, and prediction |

This alpha uses one GPU per training run. Multi-GPU training and inference serving are outside the current preview.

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

## Verify from a checkout

Run the native CUDA suite (GPU required for kernel tests):

```sh
pwsh -NoProfile -File native/build.ps1 -Arch sm_86 -Vendor
uv run --no-project --python 3.13 --with-requirements native/requirements-lm.txt --with setuptools python -m unittest discover -s native -v
```

Run the PyTorch trainer tests with `pip install .` and `python -m unittest discover -s tests`.
