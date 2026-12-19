# Train a language model with Swage Native

**Train from random weights, continue pretraining or fine-tune a LoRA adapter without PyTorch.**

Swage runs the decoder, backward pass and AdamW update in C++ and CUDA. It uses cuBLAS for matrix multiplication. Python handles tokenization, data order and checkpoints. The training dependencies are NumPy, safetensors, ml-dtypes and tokenizers.

[Measurements](../SWAGE-BENCH.md#language-models) | [Decoder source](decoder.cu) | [Python API](decoder.py)

## Requirements

The source preview targets a single NVIDIA GPU. We tested Windows x64, CUDA Toolkit 13.5, Visual Studio 2026 with C++ tools, Python 3.13 and an RTX 3060 with 12 GB. The v0.3.0 wheel uses the separate PyTorch backend.

The decoder supports bias-free Llama models with tied embeddings, standard split-half RoPE, RMSNorm, SiLU, causal attention and grouped key/value heads. It expects one `model.safetensors` file and zero dropout. Qwen3.5, GGUF, quantized training, sharded checkpoints and distributed execution are outside this preview.

BF16 checkpoint tensors expand to FP32. Full training needs about 16 bytes per parameter for weights, gradients and optimizer moments, before activations and workspaces. LoRA retains FP32 base weights. Attention memory grows quadratically with sequence length. Start with short sequences.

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

Only the optional comparison and export verification scripts require PyTorch. [The results](../results/swage-lm-validation.json) include both the native loss and the loss after a separate Transformers or PEFT reload.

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
