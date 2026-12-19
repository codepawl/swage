# Swage

Train and fine-tune PyTorch models on one device. Swage handles batching, gradient accumulation, validation, checkpoint recovery and export. Use JSON recipes from the command line or bring your own model and datasets to the Python API.

[Quick start](#quick-start) · [Python API](#python-api) · [LoRA and language models](#lora-and-language-models) · [Platforms](#platforms) · [Benchmarks](SWAGE-BENCH.md) · [Tiếng Việt](README.vi.md)

## Quick start

Try a full run with [uv](https://docs.astral.sh/uv/). This downloads the wheel and its dependencies into an isolated environment. The example generates two small CSV files locally. It needs no account, pretrained weights or GPU.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

Expect four epochs, 32 optimizer updates and a validation score. Open `swage-demo/run/metrics.json` to inspect the curve. Use a new directory when repeating the demo.

### Install in a project

Use Python 3.10 or newer. The distribution is `swage-train`, the import is `swage`, and the executable is `swage`. For NVIDIA, [select a CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) for your system. Swage requires PyTorch 2.11 or newer and NumPy. No Git checkout or compiler is required.

**uv** · Run these commands in a project with a `pyproject.toml`. Start with `uv init` in an empty folder if needed.

```sh
uv add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
uv run swage doctor
uv run swage demo my-run
```

**pip** · Use an active virtual environment. The same wheel works with `uv pip install`.

```sh
pip install https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
swage doctor
swage demo my-run
```

**Poetry** · In an existing Poetry project, install the wheel and run the same CLI.

```sh
poetry add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
poetry run swage doctor
```

The commands below assume an active environment. Prefix them with `uv run` or `poetry run` when using a project manager. The wheel is distributed through [GitHub Releases](https://github.com/codepawl/swage/releases).

### Fine-tune, resume and predict

After `swage demo my-run`, the second recipe loads the trained feature extractor, freezes it and trains a new classification head. The first command stops at a completed epoch. The next restores the optimizer, schedule, model and random number generator states.

```sh
swage train my-run/tune.json --until-epoch 1
swage train my-run/tune.json --resume
swage predict my-run/tuned/model.pt 1 0 1 0 --json
```

| Output in each run directory | Purpose |
| --- | --- |
| `config.json` | Resolved training settings, device and run identity |
| `metrics.json` | Epoch history, validation loss, best epoch, update count and phase |
| `last.pt` | Restart at the next epoch |
| `best.pt` | Best trainable weights and buffers for the matching base |
| `run.json` | CLI result and export location |
| `model.pt`, `model/` or `adapter/` | Tabular predictor, Transformers model or PEFT adapter |

For agents, add `--json` to any command. The CLI sends progress to stderr and returns one JSON document on stdout. Check the exit code and `phase` before consuming a run. Only load checkpoints you trust.

## Train on CSV data

Make separate training and validation CSVs with identical numeric feature columns in the same order and an integer label from zero to `classes - 1`. Paths resolve relative to the JSON recipe. For example, save this as `train.json` next to the CSVs and run `swage train train.json`.

```json
{
  "task": "classification",
  "model": {"target": "label", "classes": 3, "hidden": 64},
  "train": "train.csv",
  "valid": "valid.csv",
  "output": "runs/classifier",
  "training": {
    "device": "auto", "epochs": 20, "batch_size": 32, "accumulation": 2,
    "lr": 0.001, "schedule": "cosine", "patience": 3, "seed": 42
  }
}
```

For transfer learning, add `"init_from": "runs/classifier/model.pt"` and `"head_only": true` inside `model` and choose a new output directory. Keep feature order and hidden size unchanged. Omit `head_only` to initialize and update the full classifier with the same number of classes.

## Python API

```python
import torch
from torch.utils.data import TensorDataset
from swage import Config, Trainer, seed_all

seed_all(42)
x = torch.randn(320, 8)
y = (x[:, 0] + x[:, 1] > 0).long()
train = TensorDataset(x[:256], y[:256])
valid = TensorDataset(x[256:], y[256:])
model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
trainer = Trainer(model, Config(epochs=4, batch_size=16, accumulation=2, device="cpu"))
result = trainer.fit(train, valid, "runs/example", run_id="demo-v1")
print(result["best_epoch"], trainer.evaluate(valid))
```

The default task is classification using cross entropy. For regression, vision, audio or another task, provide a map-style dataset and `loss_fn(model, batch)` returning a scalar mean. Use `weight_fn(cpu_batch)` for the number of examples or valid targets in the mean. Supply `metrics(model, batch)` for additional validation means, `collate_fn` for custom batches, `optimizer_factory` for another optimizer and `callbacks` for epoch events. Frozen parameters stay outside the default AdamW optimizer.

The trainer handles partial accumulation windows, optional BF16 autocast, gradient clipping, early stopping and a constant or cosine learning rate. The lowest validation loss selects the weights restored at return. `fit(..., until_epoch=1)` and `fit(..., resume=True)` use the same output directory. Keep the original settings, architecture, device and input data. For the SDK, set `run_id` to identify the dataset, base and task. The CLI fingerprints input files. Custom sampler or external callback state must be managed by your application.

## LoRA and language models

Install the optional NLP dependencies in the same environment.

```sh
uv add "swage-train[nlp] @ https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl"
```

Use a Transformers causal model with safetensors weights. Each JSONL record contains either `{"text":"..."}` for language modeling or `{"prompt":"Question: ...\nAnswer:","completion":" ..."}` for completion-only training. The latter tokenizes the two fields separately, masks prompt and padding positions and weights the loss by valid next-token count. Supply your model's chat formatting if needed. The recipe truncates long examples at `max_length` and rejects examples with no usable target.

```json
{
  "task": "causal_lm",
  "model": {
    "base": "./base-model",
    "max_length": 512,
    "lora": {"rank": 8, "alpha": 8, "targets": ["down_proj"]}
  },
  "train": "train.jsonl",
  "valid": "valid.jsonl",
  "output": "runs/adapter",
  "training": {"epochs": 2, "device": "cuda", "bf16": true, "batch_size": 1, "accumulation": 4, "lr": 0.0003}
}
```

Change the base path and target module names to match your model. For a Hub model ID, set `revision` to the intended commit. A local base is fingerprinted for restart. Omit `lora` to train all parameters if memory permits. LoRA exports need their original base. Review adapter metadata for local paths before sharing. The `predict` CLI currently serves CSV classifiers only.

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 | CPU, NVIDIA CUDA, tabular training, Qwen3.5 2B LoRA and low-level CUDA replay |
| macOS on Apple Silicon | CPU and MPS tabular training, head fine-tuning, MPS restart and prediction on an M5 |
| Ubuntu x64 and ARM64 | CPU training, checkpoint restart, export and prediction |
| Other devices | Untested |

[CPU platform checks](https://github.com/codepawl/swage/actions/runs/50483992862) use Python 3.13. The trainer selects CUDA, then MPS, then CPU in auto mode. Use FP32 on MPS. `swage doctor --json` tests one CPU update and reports device availability. To exercise a device, run `swage demo check-gpu --device cuda` or `swage demo check-mac --device mps`. Multi-device training, distributed checkpoints and inference serving are outside this alpha.

## Low-level loops

Use `Loop` to manage the data and model mode yourself. `Replay` is a separate opt-in API for fixed CUDA updates. The higher-level trainer uses the eager loop for changing shapes, clipping and schedules.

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
