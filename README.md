# Swage

A small PyTorch training loop for one device. Bring your own model, optimizer and loss. Use the same interface to train a full model or a few unfrozen parameters. The installer includes PyTorch and NumPy. Benchmark libraries are optional.

**Alpha 0.2.0**. Tested on Windows with Python 3.13, PyTorch 2.11 and an RTX 3060. CPU supports the eager loop. CUDA replay is opt-in. Multi-GPU training, data pipelines, distributed checkpoints and inference serving remain outside this package.

## Install

Use Python 3.10 or newer in a virtual environment. The distribution is `swage-train`. Import it as `swage`. Install the versioned wheel directly from GitHub with pip or uv. No Git checkout or compiler is required.

```sh
pip install https://github.com/codepawl/swage/releases/download/v0.2.0/swage_train-0.2.0-py3-none-any.whl
```

```sh
uv pip install https://github.com/codepawl/swage/releases/download/v0.2.0/swage_train-0.2.0-py3-none-any.whl
```

Swage requires PyTorch 2.11 or newer. For a GPU environment, [choose the PyTorch build for your hardware](https://pytorch.org/get-started/locally/) first. The installer reuses a compatible installation. To install in a fresh CPU environment, choose the CPU build of PyTorch before installing Swage. CPU training works without CUDA. For a source checkout, run `pip install .` from the repository root.

### Check the installation

```sh
swage doctor
swage doctor --json
```

The check runs a tiny CPU update and reports CUDA and MPS availability. It does not download weights or start a GPU job. If the command is outside your PATH, use `python -m swage doctor` in the same environment.

## Train

Run this example on CPU.

```python
import torch
from swage import Loop

model = torch.nn.Linear(8, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

def objective(batch):
    x, labels = batch
    return torch.nn.functional.cross_entropy(model(x), labels)

loop = Loop(objective, optimizer, clip=1.0)
x = torch.randn(10, 8)
labels = torch.randint(2, (10,))
loss = loop.step((x, labels))
parts = [(x[:8], labels[:8]), (x[8:], labels[8:])]
loss = loop.accumulate(parts, weights=[8, 2])
assert loop.steps == 2
```

The loss function returns a scalar tensor and leaves backward to the loop. Put the model and batches on the same device. Set train or eval mode explicitly. The returned loss is detached and stays on device. Read it on the host at logging intervals to avoid synchronizing every step. With clipping enabled, a nonfinite gradient norm raises before the optimizer update. Clipping is off by default. Pass `bf16=True` for autocast on a device that supports it.

For fine-tuning, freeze the base and pass only trainable parameters to the optimizer. This works with a PEFT model after adding its adapters. Include any trainable head. For accumulation, supply the denominator used by each microbatch mean, such as valid tokens after masking. Equal weights are the default. Batch-dependent layers such as BatchNorm still see the individual microbatches.

## Fixed CUDA batches

```python
from swage import Replay

model = model.cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True, capturable=True)
fast = Replay(objective, optimizer)
batch = (x.cuda(), labels.cuda())
for _ in range(12):
    loss = fast.step(batch)
```

Use a tuple of dense CUDA tensors with constant shapes and dtypes. The first three calls are real warmup updates. The fourth captures forward, backward and AdamW and replays once. The graph retains device buffers. A shared side stream can be passed as `stream=` when repeatedly creating sequential loops.

The loss must be graph-safe. Avoid CPU work, host reads, input-dependent control flow and Python hooks inside the captured computation. Keep the learning rate, model mode, parameter storage, gradients and optimizer state under the loop's control. Recreate the loop after external changes. Replay has no gradient clipping or automatic recovery. Check numerical parity on your own workload before adopting it. Use `Loop` for dynamic shapes, schedules or per-step safeguards.

### Replay gradient accumulation

With Swage 0.2, one graph can run multiple forward and backward passes followed by one optimizer update. For example, use the CUDA model and tensors above with two microbatches containing five examples each.

```python
x, labels = batch
grouped = Replay(objective, optimizer)
for _ in range(12):
    microbatches = [(x[:5], labels[:5]), (x[5:], labels[5:])]
    loss = grouped.accumulate(microbatches, weights=[5, 5])
assert grouped.steps == 12
```

Choose either `step` or `accumulate` per replay instance. Shapes can differ between positions within a window, such as batches of eight and two. Each position must keep its own shape and dtype across updates. The number of microbatches and weights must also stay constant. For varying token counts, incomplete windows or a changing schedule, use `Loop.accumulate`. Replay keeps one input buffer per microbatch on the GPU. Include graph setup and device memory in comparisons.

## Checkpoint and resume

```python
from swage import restore_step, save_step

state = model.state_dict(keep_vars=True)
signature = {"model": "linear-v1", "data": "example-v1"}
save_step("step.pt", signature, state, optimizer, fast.steps + grouped.steps, {"epoch": 1}, cuda=True)
# At restart, recreate the same model, optimizer and state mapping first.
step, stats = restore_step("step.pt", signature, state, optimizer, cuda=True)
fast = Replay(objective, optimizer)
```

Resume before constructing the new loop. Add the returned step offset to the loop's new counter. On CUDA, select the model's device as the current device. For a small adapter checkpoint, pass a mapping of live trainable parameters plus mutable buffers and pin the frozen base revision in the signature. The file also stores optimizer state and the torch RNG on CPU and optionally current CUDA. Keep sampler position, scheduler, Python or NumPy RNG and any other state your task needs separately or in weights-only compatible stats. Use trusted checkpoints.

## Verify from a checkout

Install the core with `pip install .` and run `python -m unittest discover -s tests`. CUDA tests skip when no CUDA device is visible.

For the optional GPU comparison, install `pip install ".[benchmark]"` in a separate environment. The benchmark uses synthetic inputs and creates a JSON file in `results/`. Choose fresh names for each run. Mismatched model, optimizer or loss results cause a nonzero exit.

```sh
python scripts/bench_swage.py run1 --strict --steps 96 --rounds 5
python scripts/bench_swage.py pair1 --strict --graph-pair --steps 96 --rounds 4
python scripts/bench_swage.py micro1 --strict --accumulation 4 --steps 24 --rounds 5
```

See [measurements and limits](SWAGE-BENCH.md) for hardware, setup costs and failed experiments.
