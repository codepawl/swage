# Swage Native

**Train language models and dense classifiers on CUDA without PyTorch.**

[Train a language model](LLM.md) | [Fine-tune a LoRA adapter](LLM.md#run-a-first-experiment) | [Train a classifier](#train-on-csv-files) | [BF16 and FlashAttention](LLM.md#bf16-and-flashattention) | [Automatic attention selection](LLM.md#automatic-attention-selection) | [Activation memory](LLM.md#reduce-activation-memory) | [Long-context results](../SWAGE-BENCH.md#activation-memory)

The C++ engine runs forward and backward passes, computes cross entropy and updates AdamW moments and weights on the GPU. It uses cuBLAS for matrix multiplication. Swage supplies the CUDA kernels for activations, gradients, loss and the optimizer update. CUDA Graphs replay fixed shapes. The decoder masks unused targets, and the classifier handles a short final batch separately.

The Python interface uses NumPy for host data, validation, export and checkpoints. Only the optional comparison and export verification scripts import PyTorch. This source preview lives separately from the v0.3.0 wheel.

The [4-bit QLoRA guide](LLM.md#native-4-bit-qlora) covers training from a local BF16 checkpoint, resuming a run and inspecting the memory used by NF4 weights. [Compare 7B results](../SWAGE-BENCH.md#native-4-bit-qlora) for Swage, PyTorch and Unsloth.

To install the standalone language model trainer with pip or uv, follow [Install swage-cuda](LLM.md#install-swage-cuda). Run `swage-cuda doctor` to check the GPU with one update. The classifier scripts and optional vendor kernels still use a source checkout.

## Build

We tested Windows x64, Visual Studio 2026 C++ tools, CUDA Toolkit 13.5, Python 3.13 and an RTX 3060. Other systems are unverified. Run these commands from the repository root in PowerShell. The build targets `sm_86` by default.

```powershell
pwsh -File native/build.ps1 -Arch sm_86
uv run --no-project --with numpy python native/test_native.py -v
```

The four tests cover numerical gradients, AdamW, graph replay, partial batches, frozen layers, feature caching, input checks, export and restart.

## Train on CSV files

1. Prepare two CSV files with matching numeric feature columns and one integer `label` column. Labels start at zero.
2. Choose a fresh output directory. This example trains a binary classifier with two hidden ReLU layers.

   ```powershell
   uv run --no-project --with numpy python native/train.py train.csv valid.csv run --classes 2 --hidden 128 64 --epochs 5
   ```

   Each epoch prints a JSON record with training loss, validation loss, accuracy and step count. The `run/model.npz` export contains the weights with the lowest validation loss. The `run/checkpoint.npz` file keeps the latest weights, optimizer moments, step, history and best weights.

3. Resume with a higher total epoch count and the original data and settings.

   ```powershell
   uv run --no-project --with numpy python native/train.py train.csv valid.csv run --classes 2 --hidden 128 64 --epochs 10 --resume
   ```

4. Fine-tune the final layer with matching features, architecture and classes.

   ```powershell
   uv run --no-project --with numpy python native/train.py train.csv valid.csv tuned --classes 2 --hidden 128 64 --init-from run/model.npz --head-only --fixed-order
   ```

The default trainer shuffles the rows each epoch. **`--fixed-order` changes the training order** and keeps the dataset on the GPU. With `--head-only`, it also saves the outputs of the frozen layers for reuse. This costs extra GPU memory. Use it only when repeating the same order and features fits your experiment.

## Python API

From the `native` directory, you can use the trainer directly with NumPy arrays.

```python
import numpy as np
from swage_native import Trainer, logits

rng = np.random.default_rng(42)
x = rng.standard_normal((4096, 32), dtype=np.float32)
y = (x[:, 0] > x[:, 1]).astype(np.int32)
with Trainer([32, 64, 2], batch=128) as trainer:
    trainer.upload(x, y)
    for epoch in range(5):
        print(epoch + 1, trainer.train_epoch())
    weights, first_moment, second_moment = trainer.state()
    print(logits(trainer.dims, weights, x[:4]).argmax(1))
```

`train_epoch(x, y)` replaces the current dataset. `train_epoch()` reuses it. A trainer belongs to one thread and one CUDA device. Keep the same device active until the context closes.

## Limits and measurements

The classifier supports FP32 dense layers, ReLU, mean cross entropy and constant-rate AdamW. Both the dataset and the model must fit on one GPU. The NumPy checkpoint format is specific to this engine. The [decoder](LLM.md) has a separate safetensors checkpoint format. Both engines require CUDA.

[Benchmark results and limitations](../SWAGE-BENCH.md#native-cuda-preview) cover synthetic training epochs. CSV parsing, validation, checkpoint writes and export cost extra time.

To reproduce the comparisons, use a separate environment with a CUDA build of PyTorch. The comparison machine used PyTorch 2.11.0+cu128. Each command needs a fresh output path.

```powershell
uv run --no-project --with numpy --with torch==2.11.0+cu128 --index https://download.pytorch.org/whl/cu128 python native/compare.py results/local.json
uv run --no-project --with numpy --with torch==2.11.0+cu128 --index https://download.pytorch.org/whl/cu128 python native/compare.py results/local-cache.json --cache-study
```
