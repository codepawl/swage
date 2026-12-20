# swage

**Train and fine-tune models on a single device.**

[Quick start](#quick-start) | [Installation](#install-in-a-project) | [Python API](#python-api) | [Native LLM training](native/LLM.md) | [Benchmarks](SWAGE-BENCH.md) | [Tiếng Việt](README.vi.md)

swage native runs training in C++ and CUDA without PyTorch. On a 12 GB RTX 3060, we fine-tuned [Qwen2.5-7B with 4-bit QLoRA](SWAGE-BENCH.md#native-4-bit-qlora) for 1,024 updates. Peak dedicated GPU memory was 6.972 GiB on short sentiment prompts.

| Choose | How to start | What you can train |
| --- | --- | --- |
| [swage native](native/README.md) | [Install with uv or pip](native/LLM.md#install-swage-cuda) on Windows with an NVIDIA GPU | Llama, Qwen2 and [Qwen3-1.7B](SWAGE-BENCH.md#qwen3-and-14b) with full training, [LoRA and 4-bit QLoRA](native/LLM.md#native-4-bit-qlora). Also supports dense classifiers. |
| swage with PyTorch | [Install the wheel](#install-in-a-project) or [run the CPU demo](#quick-start) | [CSV classifiers](#train-on-csv-data), [language models with LoRA](#lora-and-language-models) and [custom models](#python-api). |

swage saves metrics and checkpoints for each run. The native trainer can [stop and resume inside an epoch](native/LLM.md#stop-and-resume-inside-an-epoch). It also exports the weights with the lowest validation loss.

[Compare swage, PyTorch and Unsloth](SWAGE-BENCH.md#repeated-qlora-trials-and-fused-nf4-products) | [Choose an attention backend](native/LLM.md#automatic-attention-selection) | [Long-context memory](SWAGE-BENCH.md#activation-memory)

> [!NOTE]
> [v0.3.0](https://github.com/codepawl/swage/releases/tag/v0.3.0) is an early alpha. The wheel includes only the PyTorch trainer. Native builds and performance are still evolving. [Tested platforms](#platforms). [Report an issue](https://github.com/codepawl/swage/issues/new/choose).

## Quick start

For a CUDA language model, start with the [native training guide](native/LLM.md). The CPU example below uses the PyTorch wheel.

One command takes you from sample data to a classifier you can use for predictions. The demo runs on CPU with [uv](https://docs.astral.sh/uv/) and generates its own data. The first run downloads swage, PyTorch and NumPy into an isolated environment.

```sh
uvx --from https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl swage demo swage-demo --device cpu
```

The demo trains on 256 rows and validates on 64 after each epoch. Here is a sample run on Windows. Loss values can vary.

```text
Epoch 1  step 8  loss 0.594483  validation 0.399242
Epoch 2  step 16  loss 0.317090  validation 0.244567
Epoch 3  step 24  loss 0.196916  validation 0.175711
Epoch 4  step 32  loss 0.160624  validation 0.160117
complete on cpu | best epoch 4 | validation loss 0.160117
```

After 32 optimizer updates, `swage-demo/run/model.pt` holds the classifier. The file `swage-demo/run/metrics.json` records loss and accuracy by epoch. The demo also writes `train.json` and `tune.json` so you can adapt the experiment to your own data.

## Install in a project

swage requires Python 3.10+, PyTorch 2.11+ and NumPy. The [release wheel](https://github.com/codepawl/swage/releases) installs as `swage-train` and provides both `import swage` and the `swage` command. No compiler or Git checkout is necessary.

For NVIDIA GPUs, [choose a CUDA build of PyTorch](https://pytorch.org/get-started/locally/) that matches your system.

### uv

Run these commands in a project with a `pyproject.toml`. In an empty directory, run `uv init` first.

```sh
uv add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
uv run swage doctor
```

<details>
<summary><strong>Install with pip or Poetry</strong></summary>

**pip** works in an active virtual environment. The same URL works with `uv pip install`.

```sh
pip install https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
swage doctor
```

**Poetry** can add the wheel directly to your project.

```sh
poetry add https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl
poetry run swage doctor
```

</details>

`swage doctor` runs one CPU update and reports CUDA and MPS availability. The examples below use an active environment. With uv or Poetry, prefix each `swage` command with `uv run` or `poetry run`.

## Fine-tune, resume and predict

The demo includes a second experiment. It freezes the feature extractor from the first run and trains a new classification head. The original model stays in `run/` and the new model goes to `tuned/`.

1. If you skipped the quick start, run `swage demo swage-demo --device cpu` once. The demo needs an empty directory.
2. Pause fine-tuning after the first epoch.

   ```sh
   swage train swage-demo/tune.json --until-epoch 1
   ```

   The CLI prints `paused`. swage saves the training state in `swage-demo/tuned/`.

3. Resume from the same recipe.

   ```sh
   swage train swage-demo/tune.json --resume
   ```

   Training continues at epoch 2 with the saved weights, optimizer, learning rate schedule and random number generator states.

4. Classify a row with the exported model.

   ```sh
   swage predict swage-demo/tuned/model.pt 1 0 1 0 --json
   ```

   The response includes the predicted label, class probabilities and feature order.

### Inside a run

| File in the CLI output directory | What it tells you |
| --- | --- |
| `config.json` | Which settings, device and run ID swage used |
| `metrics.json` | Loss and validation metrics by epoch, best epoch and update count |
| `last.pt` | Training state at the last completed epoch |
| `best.pt` | Trainable weights and buffers from the epoch with the lowest validation loss |
| `run.json` | Whether training paused or finished and where to find the export |
| `model.pt`, `model/` or `adapter/` | The CSV classifier, Transformers model or PEFT adapter |

Resuming requires both `last.pt` and `best.pt`. Keep the original data and settings. Only load checkpoints you trust.

**For agents and scripts**, `--json` sends a single JSON document to stdout. Progress goes to stderr. Check the exit code and the training result's `phase` field before using the export.

## Train on CSV data

1. Prepare separate training and validation files with identical numeric feature columns in the same order.
2. Use integer labels from `0` to `classes - 1` in the `label` column.
3. Save the recipe as `train.json` beside the CSV files. swage resolves paths relative to the recipe.
4. Run `swage train train.json`. The exported classifier goes to `runs/classifier/model.pt`.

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

With `Trainer`, you define the model and datasets in Python. swage handles batching, optimizer updates, validation and checkpoints.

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

The default task uses cross entropy for classification. For regression, vision or audio, use a map-style dataset and provide your own objective.

| Argument | What to supply |
| --- | --- |
| `loss_fn(model, batch)` | A scalar tensor with the mean loss |
| `weight_fn(cpu_batch)` | The number of examples or valid targets in that mean |
| `metrics(model, batch)` | Additional validation means |
| `collate_fn` | A function that assembles examples into batches |
| `optimizer_factory` | A custom optimizer in place of AdamW |
| `callbacks` | Functions that receive epoch events |

`Trainer` handles partial accumulation windows, optional BF16 autocast, gradient clipping, early stopping and constant or cosine learning rates. The default AdamW optimizer skips frozen parameters. When `fit` returns, the model holds the weights with the lowest validation loss.

### Resume a Python experiment

1. Set `run_id` to identify the dataset, base model and task. The CLI fingerprints the input files automatically.
2. Call `fit(..., until_epoch=1)` to pause after one epoch.
3. Call `fit(..., resume=True)` with the same output directory, settings, architecture, device and data.

Your application manages any custom sampler or external callback state.

## LoRA and language models

The following recipe uses the PyTorch wheel. For independent C++ and CUDA training, see [swage native](native/LLM.md).

The language model recipe supports full fine-tuning and LoRA through Transformers and PEFT.

Install the optional NLP dependencies in your uv project.

```sh
uv add "swage-train[nlp] @ https://github.com/codepawl/swage/releases/download/v0.3.0/swage_train-0.3.0-py3-none-any.whl"
```

1. Choose a Transformers causal model with safetensors weights.
2. Prepare training and validation files in JSONL format.
3. Adapt the recipe below to your model and save it as `lora.json`.
4. Run `swage train lora.json`. The LoRA adapter goes to `runs/lora/adapter/`.

Each JSONL record contains either `{"text":"..."}` for language modeling or `{"prompt":"Question: ...\nAnswer:","completion":" ..."}` for completion-only training. The latter tokenizes the two fields separately, masks prompt and padding positions and weights the loss by valid next-token count. Supply your model's chat formatting if needed. The recipe truncates long examples at `max_length` and rejects examples with no usable target.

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
  "output": "runs/lora",
  "training": {"epochs": 2, "device": "cuda", "bf16": true, "batch_size": 1, "accumulation": 4, "lr": 0.0003}
}
```

Change the base path and target module names to match your model. For a Hub model ID, set `revision` to the intended commit. swage fingerprints local base files for restart. Omit `lora` to train all parameters if memory permits.

LoRA exports need their original base. Review adapter metadata for local paths before sharing. The `predict` CLI currently serves CSV classifiers only.

## Platforms

| Platform | Verified scope |
| --- | --- |
| Windows x64 | CPU, NVIDIA CUDA, tabular training, Qwen3.5 2B LoRA and low-level CUDA replay |
| macOS on Apple Silicon | CPU and MPS tabular training, head fine-tuning, MPS restart and prediction on an M5 |
| Ubuntu x64 and ARM64 | CPU training, checkpoint restart, export and prediction |
| Other devices | Untested |

[CPU platform checks](https://github.com/codepawl/swage/actions/runs/50483992862) use Python 3.13. The trainer selects CUDA, then MPS, then CPU in auto mode. Use FP32 on MPS. `swage doctor --json` tests one CPU update and reports device availability. To exercise a device, run `swage demo check-gpu --device cuda` or `swage demo check-mac --device mps`. Multi-device training, distributed checkpoints and inference serving are outside this alpha.

### What the benchmarks measure

The [benchmarks](SWAGE-BENCH.md) cover language model training steps, synthetic classifier epochs and low-level optimizer updates. The QLoRA reports separate setup, update time and validation scores. The [startup measurements](SWAGE-BENCH.md#startup-and-validation) include kernel selection. The runs use fixed update counts and do not measure time to a target accuracy.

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

The loss function returns a scalar tensor and leaves backward to the loop. Put the model and batches on the same device. Set train or eval mode explicitly. The returned loss is detached and stays on device. Read it on the host at logging intervals to avoid synchronizing every step.

With clipping enabled, a nonfinite gradient norm raises before the optimizer update. Clipping is off by default. Pass `bf16=True` for autocast on a device that supports it.

For fine-tuning, freeze the base and pass only trainable parameters to the optimizer. This works with a PEFT model after adding its adapters. Include any trainable head. For accumulation, supply the denominator used by each microbatch mean, such as valid tokens after masking. Equal weights are the default. Batch-dependent layers such as BatchNorm still see the individual microbatches.

## Fixed CUDA batches

This example continues from the `Loop` example above.

```python
from swage import Replay

model = model.cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True, capturable=True)
fast = Replay(objective, optimizer)
batch = (x.cuda(), labels.cuda())
for _ in range(12):
    loss = fast.step(batch)
```

Use a tuple of dense CUDA tensors with constant shapes and dtypes. The first three calls are real warmup updates. The fourth captures forward, backward and AdamW and replays once. The graph retains device buffers. For sequential loops, pass a shared side stream with `stream=`.

The loss must be graph-safe. Avoid CPU work, host reads, input-dependent control flow and Python hooks inside the captured computation. Keep the learning rate, model mode, parameter storage, gradients and optimizer state under the loop's control. Recreate the loop after external changes.

Replay has no gradient clipping or automatic recovery. Check numerical parity on your own workload before adopting it. Use `Loop` for dynamic shapes, schedules or per-step safeguards.

### Replay gradient accumulation

One graph can run multiple forward and backward passes followed by one optimizer update. For example, use the CUDA model and tensors above with two microbatches containing five examples each.

```python
x, labels = batch
grouped = Replay(objective, optimizer)
for _ in range(12):
    microbatches = [(x[:5], labels[:5]), (x[5:], labels[5:])]
    loss = grouped.accumulate(microbatches, weights=[5, 5])
assert grouped.steps == 12
```

Choose either `step` or `accumulate` per replay instance. Shapes can differ between positions within a window, such as batches of eight and two. Each position must keep its own shape and dtype across updates. The number of microbatches and weights must also stay constant.

For varying token counts, incomplete windows or a changing schedule, use `Loop.accumulate`. Replay keeps one input buffer per microbatch on the GPU. Include graph setup and device memory in comparisons.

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

Resume before constructing the new loop. Add the returned step offset to the loop's new counter. On CUDA, select the model's device as the current device. For a small adapter checkpoint, pass a mapping of live trainable parameters plus mutable buffers and pin the frozen base revision in the signature.

The file also stores optimizer state and the PyTorch random number generator state for CPU and optionally the current CUDA device. Keep sampler position, scheduler, Python or NumPy RNG and any other state your task needs separately or in weights-only compatible stats. Use trusted checkpoints.

## Verify from a checkout

Install the core with `pip install .` and run `python -m unittest discover -s tests`. CUDA tests skip when no CUDA device is visible.

For the optional GPU comparison, install `pip install ".[benchmark]"` in a separate environment. The benchmark uses synthetic inputs and creates a JSON file in `results/`. Choose fresh names for each run. Mismatched model, optimizer or loss results cause a nonzero exit.

```sh
python scripts/bench_swage.py run1 --strict --steps 96 --rounds 5
python scripts/bench_swage.py pair1 --strict --graph-pair --steps 96 --rounds 4
python scripts/bench_swage.py micro1 --strict --accumulation 4 --steps 24 --rounds 5
```

See [measurements and limits](SWAGE-BENCH.md) for hardware, setup costs and failed experiments.
