# Train a language model with Swage Native

**Train from random weights, continue pretraining or fine-tune a LoRA adapter without PyTorch.**

Swage runs the decoder, backward pass and AdamW update in C++ and CUDA. It uses cuBLAS for matrix multiplication. Python handles tokenization, data order and checkpoints. The training dependencies are NumPy, safetensors, ml-dtypes and tokenizers.

[Measurements](../SWAGE-BENCH.md#language-models) | [Decoder source](decoder.cu) | [Python API](decoder.py)

## Requirements

The source preview targets a single NVIDIA GPU. We tested Windows x64, CUDA Toolkit 13.5, Visual Studio 2026 with C++ tools, Python 3.13 and an RTX 3060 with 12 GB. The v0.3.0 wheel uses the separate PyTorch backend.

The decoder supports bias-free Llama models with tied or separate output embeddings. It uses standard split-half RoPE, RMSNorm, SiLU and grouped key/value heads. It expects one `model.safetensors` file and zero dropout. Qwen3.5, GGUF, quantized training, sharded checkpoints and distributed execution are outside this preview.

By default, BF16 checkpoint tensors expand to FP32. Full training needs about 16 bytes per parameter for weights, gradients and optimizer moments, before activations and workspaces. Use [BF16 and FlashAttention](#bf16-and-flashattention) to reduce memory for LoRA. Start with short sequences.

## Run a first experiment

Run the PowerShell examples from the repository root. Use new directories for data and output. The examples use [uv](https://docs.astral.sh/uv/).

1. Build the shared library for your GPU. The RTX 3060 uses `sm_86`.

   ```powershell
   pwsh -File native/build.ps1 -Arch sm_86
   $uvArgs = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt','python')
   uv @uvArgs -m unittest discover -s native -v
   ```

2. Download the three files from [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2).

   ```powershell
   $base = 'data/SmolLM2-135M'
   $rev = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
   New-Item -ItemType Directory -Path $base -ErrorAction Stop
   foreach ($file in 'config.json','tokenizer.json','model.safetensors') {
       curl.exe -fsSL --retry 3 -o "$base/$file" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/$rev/$file"
       if ($LASTEXITCODE) { throw "Could not download $file" }
   }
   ```

3. Generate 12 training pairs and four validation pairs for a text-formatting task.

   ```powershell
   uv @uvArgs native/lm_example.py data/words --tiny-from $base
   $pairs = @('data/words/train.jsonl','data/words/valid.jsonl')
   ```

4. Train a rank-4 adapter on the query and value projections of every layer.

   ```powershell
   uv @uvArgs native/train_lm.py $base @pairs data/tuned --length 32 --batch 2 --rank 4 --lr 0.0003 --base-id HuggingFaceTB/SmolLM2-135M
   ```

   The first JSON record reports 230,400 trainable parameters and the initial validation loss. Each epoch prints the step count, training loss and validation loss.

5. Resume from the last completed epoch.

   ```powershell
   uv @uvArgs native/train_lm.py $base @pairs data/tuned --length 32 --batch 2 --rank 4 --lr 0.0003 --base-id HuggingFaceTB/SmolLM2-135M --resume --epochs 2
   ```

   `--epochs` sets the total number of epochs. Swage checks the data, base, tokenizer and training settings before restoring weights and AdamW moments.

## Full training

The default mode updates every parameter. This command fine-tunes all 134,515,008 parameters of the downloaded checkpoint.

```powershell
uv @uvArgs native/train_lm.py $base @pairs data/full --length 32 --batch 2 --lr 0.000001
```

For training from scratch, `--scratch` reads the configuration and tokenizer and initializes new weights. The example generator creates a two-layer, 6.64M-parameter configuration in `data/words`.

```powershell
uv @uvArgs native/train_lm.py data/words @pairs data/scratch --scratch --epochs 2 --length 32 --batch 2 --lr 0.001
```

For [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71), use its own three files. We tested `--length 32 --batch 1 --rank 4 --lr 0.0001`. Full training at that size exceeds the test GPU's memory.

## BF16 and FlashAttention

Rebuild `native/build.ps1` after updating an existing checkout. The decoder library interface has changed. Python reports a rebuild error if the old DLL is still present.

| Option | What changes |
| --- | --- |
| `--bf16` | Use BF16 inputs for large matrix products and FP32 accumulation on NVIDIA GPUs with compute capability 8.0 or higher. |
| `--flash` | Use Swage's tiled implementation of the FlashAttention algorithm for causal attention with 64 channels per head. |
| `--checkpoint-blocks` | Keep block boundaries and recompute internal activations during backward. This saves GPU memory at the cost of another forward pass through each block. |
| `--tune` | Benchmark cuBLASLt projection kernels on the local GPU before BF16 LoRA training. |

The default is FP32 with dense attention. You can enable BF16 and FlashAttention independently. In LoRA mode, frozen matrices stay in BF16 and normalization scales, adapters, accumulated gradients and AdamW state stay in FP32. Full training preserves the FP32 master weights. It uses conversion buffers, so BF16 can increase memory for full updates.

The [CUDA attention kernel](flash.cuh) processes eight keys at a time using an online softmax. It retains row log-normalizers and reconstructs probabilities during backward. The attention arithmetic stays in FP32. Swage also reuses scratch gradients between decoder blocks. Dense attention still stores a quadratic score matrix. Sequence length affects speed and memory on both paths.

For short 32-token runs, try `--bf16 --flash`. At 128 tokens, dense attention with `--bf16 --tune` gave the highest warm throughput on both tested models.

For a memory-constrained run, try `--bf16 --checkpoint-blocks` and measure with and without `--flash`. Block checkpointing operates in GPU memory. The separate `last.safetensors` file handles restarts.

### Tune a larger adapter

The example below assumes the same PowerShell setup and JSONL files as the first experiment. Supply a local [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) directory with the same three filenames as the 135M model.

```powershell
uv @uvArgs native/train_lm.py data/SmolLM2-1.7B @pairs data/large --base-id HuggingFaceTB/SmolLM2-1.7B --rank 4 --length 32 --lr 0.0001 --bf16 --flash --tune
```

We also tested [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6). Change both the directory and `--base-id` when switching models.

Tuning uses an 8 MiB workspace plus temporary buffers. It runs once per process without updating weights. The first JSON record reports the selection time and the number of selected plans. Tuning can cost more than it saves on short runs. Keep the same flags when resuming. Tuning runs again after restart and can select different kernels.

[See the BF16 benchmarks](../SWAGE-BENCH.md#bf16-and-flashattention) for measured times, loss changes and GPU memory. Validate on your own data before committing to a longer run.

## Use your own data

Each line in a UTF-8 JSONL file contains one of these records.

```jsonl
{"text":"Rain collected in the blue bowl."}
{"prompt":"What color was the bowl?\nAnswer:", "completion":" Blue."}
```

Text records train on next-token prediction. Swage splits long texts into windows and retains the prediction across each boundary. For supervised fine-tuning, Swage tokenizes prompt and completion separately. It masks prompt and padding targets and supervises the completion and final EOS. Both fields must fit within `--length` together. Include any chat template in the text yourself.

The trainer shuffles examples by epoch and masks unused rows of the last minibatch. It keeps tokenized examples in host RAM. The learning rate is constant. Each minibatch produces one update. CUDA Graphs replay updates after warmup. Use `--no-graph` for the uncaptured path.

## Run outputs

| Path | Contents |
| --- | --- |
| `metrics.json` | Epoch history with loss weighted by the number of supervised targets |
| `last.safetensors` | Current trainable tensors, AdamW moments, step, history and input fingerprints |
| `best/` with full training | Model weights, configuration and tokenizer from the lowest validation loss |
| `best/` with LoRA | PEFT adapter weights and configuration. Reload with the original base revision. |

Only the optional comparison and export verification scripts require PyTorch. For mixed precision or FlashAttention, the verification script reloads both exports in FP32 and reports the original training loss separately. [The results](../results/swage-lm-validation.json) include both the native loss and the loss after a separate Transformers or PEFT reload.

## Reproduce the comparisons

Use a separate CUDA environment for the reference frameworks. The commands pin the versions we tested. The commands below use the same PowerShell session as the example.

```powershell
$ref = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt',
    '--index','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
    '--with','torch==2.11.0+cu128','--with','transformers==5.18.0','--with','peft==0.22.0',
    '--with','accelerate==1.16.0','--with','lightning-fabric==2.6.1','python')
uv @ref native/check_lm_export.py data/tuned data/words/valid.jsonl --base $base --length 32 --batch 2
uv @ref native/compare_lm.py $base results/local-lm.json --base-revision $rev
uv @ref native/compare_lm.py data/SmolLM2-1.7B results/local-large.json --base-revision effd688a12921b4cc83e3312b6feb579f70f9c71 --ranks 4 --steps 8 --length 32 --rounds 2
```

### Reproduce the BF16 benchmarks

The following commands use the reference environment above. Set `$small` to the TinyLlama-1.1B-Chat-v1.0 directory and `$large` to SmolLM2-1.7B. The [published result files](../SWAGE-BENCH.md#bf16-and-flashattention) record the original model revisions. Choose new output paths each time.

```powershell
$small = 'data/TinyLlama-1.1B-Chat-v1.0'
$large = 'data/SmolLM2-1.7B'
$common = @('--bf16','--ranks','4','--loss-tolerance','0.1','--rounds','2')
$short = @('--length','32','--steps','20','--engines','torch_graph','native_flash_tuned','native_flash','native_graph')
$long = @('--engines','torch_graph','native_flash_tuned','native_tuned')
uv @ref native/compare_lm.py $small results/small32.json @common @short torch accelerate fabric
uv @ref native/compare_lm.py $large results/large32.json @common @short
uv @ref native/compare_lm.py $small results/small128.json @common --length 128 --steps 12 @long
uv @ref native/compare_lm.py $large results/large128.json @common --length 128 --steps 12 @long
uv @ref native/compare_lm.py $large results/large512.json @common --length 512 --steps 8 @long
uv @ref native/compare_lm.py $large results/checkpoint.json @common --length 512 --steps 8 --engines torch_graph native_flash_checkpoint_tuned native_checkpoint_tuned
```
