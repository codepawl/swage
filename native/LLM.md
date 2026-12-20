# Train a language model with swage

Use `swage-cuda` to train from scratch, continue pretraining or fine-tune with LoRA or 4-bit QLoRA. It runs without PyTorch.

[Install](#install-swage-cuda) | [First run](#run-a-first-experiment) | [Resume training](#stop-and-resume-inside-an-epoch) | [Benchmarks](../SWAGE-BENCH.md)

## Requirements

The current alpha uses one NVIDIA GPU per training run.

We tested Windows x64, CUDA Toolkit 13.5, Visual Studio 2026 with C++ tools, Python 3.13 and an RTX 3060 with 12 GB.

The decoder supports bias-free Llama models and Qwen2 models with Q, K and V biases, including the two Qwen2.5 checkpoints below. It accepts tied or separate output embeddings, standard split-half RoPE, RMSNorm, SiLU, grouped key/value heads and zero dropout. Use `model.safetensors` or a local `model.safetensors.index.json` with all its shards in the same directory.

For [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), the decoder applies per-head RMSNorm before rotary embeddings. An extra tied output head must match the input table byte for byte. Qwen3 variants where head width times attention heads differs from hidden size are unsupported.

Sliding-window attention, scaled RoPE, Qwen3.5, GGUF, prequantized weights and distributed execution are outside this preview. The loader uses 64-bit offsets for frozen weights. Each tensor and the total trainable parameter count must fit in a signed 32-bit index. Use LoRA for the 3B models.

By default, BF16 checkpoint tensors expand to FP32. Full training needs about 16 bytes per parameter for weights, gradients and optimizer moments, before activations and workspaces. Use [BF16 and FlashAttention](#bf16-and-flashattention) to reduce memory for LoRA. Start with short sequences.

## Install swage-cuda

Use Python 3.11 or later and a local CUDA Toolkit with nvcc and cuBLAS. On Windows, install the Visual Studio x64 C++ tools, Git and PowerShell 7. Run either installer inside your environment. Both compile the extension locally.

```powershell
$env:SWAGE_CUDA_ARCH = 'sm_86'
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

With pip, run `pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"`. Choose the architecture for your GPU before installing. The default is `sm_86`. Set `CUDA_PATH` to the Toolkit on Windows.

```powershell
swage-cuda doctor
swage-cuda plan data/Qwen2.5-7B --length 4096 --rank 4
swage-cuda train --help
```

The doctor runs one NF4 optimizer update and prints JSON. Check that `step` is 1 and `torch_imported` is false.

The planner reads the local config and budgets for BF16 block checkpoints plus a 512 MiB reserve. Compare the estimate with free VRAM and leave room for other applications.

To move checkpoints to RAM, use `--host-checkpoints` with `plan` and `--checkpoint-blocks --activation-storage bf16-host` with `train`. If the model has a separate output head, add `--host-embeddings` to both commands to save more VRAM. Reduce the batch or length if the estimate still exceeds free memory.

The standard build includes native FlashAttention. For cuDNN and CUTLASS, use the [vendor build](#automatic-attention-selection) and run the scripts from the checkout. We tested the Windows wheel with CPython 3.13. The Linux build path is experimental and untested.

### Stream frozen weights from RAM

Start with `--host-embeddings` on an untied model. If you still need room, stream a prefix of frozen NF4 blocks. This example plans a 4K run before allocating memory.

```powershell
$base = 'data/Qwen2.5-7B'
$memory = @('--batch','1','--length','4096','--rank','4','--host-embeddings','--host-layers','4','--async-checkpoints')
swage-cuda plan $base @memory --host-checkpoints
swage-cuda train $base data/train.jsonl data/valid.jsonl runs/streamed @memory --nf4 --no-graph --checkpoint-blocks --activation-storage bf16-host
```

For 8K, set the length to `8192` and the host layer count to `14`. Use a fresh output directory. The [RTX 3060 measurements](../SWAGE-BENCH.md#nf4-memory-and-speed-across-seeds) used the vendor build with `--backend cudnn` and no projection tuning. The standard wheel selects a built-in kernel. Check `budget_bytes` against free VRAM and leave room for other programs.

For the CPU data buffers, add `pinned_host_bytes` and `host_embedding_bytes`, then subtract `pinned_embedding_bytes` once. Both totals include the same transfer window of up to 512 rows. Allow extra RAM for loading and the runtime.

* `--host-layers N` keeps the first N blocks of NF4 codes in pinned RAM. Two GPU slots alternate between the current block and the next one. Scales stay on the GPU. Choose 3 through the model depth, or 0 to disable streaming. Use the standard NF4 gate with block checkpointing.
* `--async-checkpoints` copies residuals on a separate CUDA stream. Use `bf16-host` or `host` checkpoint storage. The last two residuals stay on the GPU.
* Python accepts `host_layers=4, async_checkpoints=True` with the same storage settings. Changing the storage location preserves the packed cache format. Transfer speed depends on the PCIe link.

### Stop and resume inside an epoch

Use local JSONL files with one `{"text":"..."}` or `{"prompt":"...","completion":"..."}` per line. Prompt tokens do not contribute to loss. This example assumes enough training rows for more than ten updates.

```powershell
$runArgs = @('data/Qwen2.5-7B','data/train.jsonl','data/valid.jsonl','runs/first',
  '--rank','4','--nf4','--length','512','--checkpoint-blocks','--activation-storage','bf16',
  '--accumulate-steps','4','--max-grad-norm','1','--warmup-steps','5','--decay-steps','100',
  '--checkpoint-every','10','--nf4-cache','cache/private','--base-id','Qwen/Qwen2.5-7B')
swage-cuda train @runArgs --stop-after 10
swage-cuda train @runArgs --resume
```

Each update divides the accumulated gradient by the number of supervised tokens, clips the global norm once and takes one AdamW step. The last group can be smaller. Warmup reaches the peak learning rate at the specified step. Optional linear decay ends at 10% of the peak. LoRA targets Q and V with alpha equal to rank and zero dropout.

`--stop-after` counts absolute optimizer steps. A checkpoint stores the shuffled data position, optimizer moments, step and partial loss totals. The seed and epoch reproduce the order. Resume with matching inputs and settings. The run writes `last.safetensors`, a validation loss winner under `best/` and one row per completed epoch in `metrics.json`.

`--nf4-cache` stores derived model weights. Use a private directory with enough space and keep the originals.

The Qwen2.5-7B cache takes 3.23 GiB. Rebuild the native library when upgrading to cache format v2. The first run creates a new file from the original weights and leaves the v1 file intact.

Each run verifies the source files, cache format, size, checksum and scales. Missing or invalid caches trigger repacking. See [startup measurements](../SWAGE-BENCH.md#startup-and-replay).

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

## Native 4-bit QLoRA

Use `--nf4 --rank 4` to train Q and V adapters on an ordinary local BF16 checkpoint. Swage quantizes the frozen attention and MLP matrices on the GPU during loading. The native environment needs neither PyTorch nor bitsandbytes. [See the 7B comparison](../SWAGE-BENCH.md#native-4-bit-qlora) before choosing a batch size.

Start with the library build, `$uvArgs` and `$pairs` from [the first experiment](#run-a-first-experiment). Put the four original weight shards, their index, `tokenizer.json` and `config.json` from [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796) in `data/Qwen2.5-7B`. Keep the original filenames. The weights take about 15.2 GB on disk. For your own data, replace `$pairs` with the two JSONL paths.

```powershell
$q7 = 'data/Qwen2.5-7B'
$qlora = @('--base-id','Qwen/Qwen2.5-7B','--nf4','--rank','4','--lr','0.0001',
           '--length','512','--batch','2','--checkpoint-blocks','--tune')
uv @uvArgs native/train_lm.py $q7 @pairs data/nf4-demo @qlora
uv @uvArgs native/train_lm.py $q7 @pairs data/nf4-demo @qlora --resume --epochs 2
```

The first command trains one epoch. The second restores adapter weights, AdamW moments and the step counter. `best/` contains a PEFT adapter. Reload it with the same base and NF4 settings. Switching between BF16 and NF4 changes the effective base weights, so Swage rejects that change at resume.

* The [CUDA quantizer](nf4.cuh) stores a four-bit code per weight and one BF16 absolute maximum for each group of 64. The maximum comes from BF16 weights, so storing it in BF16 is exact. Code selection and reconstruction use FP32 arithmetic. It leaves the embeddings and output head in BF16 and uses FP32 for norms, biases, adapters and optimizer state. There is no nested quantization.
* `--nf4` turns on BF16 and tiled causal attention. Use a positive rank and a supported pretrained decoder with a hidden size divisible by 64. Swage expands the active projection into a reusable BF16 buffer for cuBLAS. Gate and up share a single expansion. Swage recomputes these weights during backward.
* Try `--batch 1 --activation-storage bf16 --checkpoint-blocks` for longer sequences. This changes residual precision. Record it with the results. To match the [8K capacity test](../results/swage-nf4-7b-8192-swage.json) in the training CLI, add `--length 8192 --no-graph --tune`. CUDA Graphs are on by default. Add `--no-graph` for eager execution.
* For an untied head, `--host-embeddings` keeps the BF16 input table in system RAM. Each batch transfers only the selected rows. The output head remains on the GPU. The option trades host memory and transfer time for VRAM. Weight values and optimizer state are unchanged.
* The Python API accepts `Decoder(..., rank=4, bf16=True, flash=True, nf4=True)`. Inspect `nf4_count` and `buffer_bytes` to check packing. Calling `loss, ms = model.run(x, y, trace=True)` applies **one real optimizer update** eagerly. CUDA events add overhead, so measure throughput separately.

With block checkpointing, the frozen BF16 MLP recomputes only the gate and up outputs needed for backward. It skips the activation, down projection and residual addition during replay. The down projection still runs on the original forward pass and to compute input gradients.

The NF4 output head reuses the projection buffer when an aligned tile of FP32 scores and BF16 gradients fits. Short batches can reuse it without block checkpointing. Batches above 256 positions need block checkpointing for reuse. The decoder saves the final logit row and falls back to separate buffers when necessary.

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

## Evaluate held-out prompts

For supervised runs, `compare_nf4.py` accepts `--seed` for prompt order and `--adapter-seed` for LoRA initialization. Defaults are 19 and 42. To score both the validation winner and final adapter, add `--test-size 256 --select-by macro_f1` to each engine and provide the [pinned test split](https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/blob/c572aed01a811a1dbc68e9aed9f9e684980a10a2/UIT-VSFC_test.csv) as `test.csv`. The default selection metric is loss. Use a multiple of the batch size. The sampler removes repeated tokenized prompts across all splits.

The benchmark keeps the best trained adapter in CPU memory, choosing the earlier step on a tie. It evaluates test prompts only after training and records both scores in JSON. Step zero is a baseline. Test scores never select a checkpoint. Extra copies and test inference count toward wall time. Use separate timing runs with identical options across engines.

## BF16 and FlashAttention

Rebuild `native/build.ps1` after updating an existing checkout. The decoder library interface has changed. Python reports a rebuild error if the old DLL is still present.

| Option | What changes |
| --- | --- |
| `--bf16` | Use BF16 inputs for large matrix products and FP32 accumulation on NVIDIA GPUs with compute capability 8.0 or higher. |
| `--flash` | Run causal FlashAttention at head width 64. With `--bf16`, use Tensor Cores at width 64 or 128. |
| `--backend auto` | With BF16 Flash, profile the installed training kernels for this GPU and tensor shape. This is the default. |
| `--backend native`, `cudnn` or `cutlass` | Pin a backend for a controlled experiment. A forced vendor backend fails if unsupported. |
| `--workspace-mib 256` | Limit additional workspace for each SDPA candidate in MiB. This does not cap total GPU memory. |
| `--checkpoint-blocks` | Keep block boundaries and recompute internal activations during backward. This saves GPU memory at the cost of another forward pass through each block. |
| `--activation-storage gpu`, `bf16`, `host` or `bf16-host` | Select where BF16 Flash LoRA keeps block checkpoints. The default keeps FP32 residuals on the GPU. |
| `--tune` | Profile cuBLASLt projections for BF16 LoRA or reuse matching choices. |
| `--kernel-cache PATH` | Set the tuning directory. The training CLI uses the local application cache by default. |
| `--no-kernel-cache` | Skip cache reads and writes, including on resume. |

The default is FP32 with dense attention. You can enable BF16 and FlashAttention independently. In ordinary BF16 LoRA, frozen matrices stay in BF16 and normalization scales, adapters, accumulated gradients and AdamW state stay in FP32. Full training preserves the FP32 master weights. It uses conversion buffers, so BF16 can increase memory for full updates.

The [built-in BF16 kernel](flash_bf16.cuh) assigns 16 rows to each warp. It processes visible 16 by 16 tiles with Tensor Core instructions, online softmax and FP32 accumulators. Backward recomputes probabilities from the row log-normalizers. Query heads share packed keys and values.

The [FP32 path](flash.cuh) remains available with `--flash` alone. Both paths use linear attention storage. Computation still grows quadratically with sequence length.

For BF16 LoRA, Swage processes the frozen output layer in slices of up to 256 tokens. Each slice uses the same count of supervised targets across the batch. With FlashAttention enabled, Swage also combines the frozen gate and up projections and stores their activations in BF16. Expect some numerical drift relative to dense attention. Check validation loss on your own data.

For long inputs, start with `--bf16 --flash --checkpoint-blocks`. Remove `--checkpoint-blocks` if you have enough VRAM to keep activations. The separate `last.safetensors` file handles restarts. Rebuild before using this version and start a new run when comparing kernels.

### Reduce activation memory

Rebuild the native library before using these options. With BF16 Flash LoRA, Swage fuses RMSNorm and conversion to BF16 before the gate and up projections. It overwrites the packed pair with its own gradients. During block checkpointing, the same allocation also serves as attention workspace.

Swage reuses the unpacked Q, K and V projection buffer in both directions. The LoRA B projection adds its result directly to the base projection. These changes apply automatically.

Use `--rank 4 --bf16 --flash --checkpoint-blocks` with one of the following settings. All modes keep AdamW state and adapter weights in FP32.

| Storage | Block residuals | Tradeoff |
| --- | --- | --- |
| `--activation-storage gpu` | FP32 on GPU | Default precision, no transfers to host memory |
| `--activation-storage bf16` | BF16 on GPU | Half the checkpoint bytes. The skip addition rounds each block output once. Forward and backward both use the rounded value, which can change loss and gradients. |
| `--activation-storage host` | FP32 in pinned RAM with two GPU slots | Preserves FP32 residuals. Requires at least three blocks and adds transfers in both directions during training. |
| `--activation-storage bf16-host` | BF16 in pinned RAM with two GPU slots | Same rounding as `bf16`. Requires at least three blocks. |

For batch size B, length T, hidden width H and depth L, `host` pins `4 * B * T * H * (L - 1)` bytes until the decoder closes. `bf16-host` pins half that amount. Check available system RAM first. On SmolLM2-1.7B with batch one the FP32 mode takes 736 MiB at 4K and 1,472 MiB at 8K. The core copies each interior checkpoint on the compute stream. Validation skips the transfers.

In Python, pass the same mode to `Decoder`, for example `activation_storage="bf16-host"`. You can switch between RAM and GPU storage on resume if you keep the same checkpoint precision.

The initial training JSON and `Decoder.buffer_bytes` expose selected allocation capacities in bytes. `pinned_host` is CPU memory. `pair_workspace` includes shared attention scratch. This breakdown excludes driver allocations and some model state. Use the [benchmark](../SWAGE-BENCH.md#activation-memory) for device-wide peaks.

### Automatic attention selection

The standard build has the native CUDA kernel. On Windows x64, build with `-Vendor` to add [cuDNN SDPA](https://docs.nvidia.com/cudnn/operations/Attention/) and [CUTLASS fused attention](https://github.com/NVIDIA/cutlass/tree/v4.9.0/examples/41_fused_multi_head_attention). This requires the CUDA 13 toolkit, the Visual Studio C++ tools, uv and Python 3.13.

It downloads pinned NVIDIA headers and the cuDNN 9.29 runtime into the ignored `build/vendor` directory. The packages retain their upstream licenses. We tested `sm_86` on an RTX 3060.

```powershell
pwsh -NoProfile -File native/build.ps1 -Vendor -Arch sm_86
$uvArgs = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt','python')
uv @uvArgs -m unittest discover -s native -v
uv @uvArgs native/train_lm.py data/Qwen2.5-3B data/train.jsonl data/valid.jsonl data/auto-run --base-id Qwen/Qwen2.5-3B --rank 4 --length 2048 --bf16 --flash --checkpoint-blocks --backend auto --tune
```

Swage builds one plan per decoder before loading weights. It checks sampled outputs and Q, K and V gradients against the built-in BF16 kernel. It skips candidates with a nonfinite sample, a relative L2 gap above 0.04 or a workspace over the configured limit. With CUDA Graphs enabled, it also checks capture and replay.

The selector times five GPU iterations per eligible backend in rotating order. Each iteration covers forward and backward plus a second forward when block checkpointing is enabled. It includes CUTLASS key and value expansion for grouped heads. It excludes projections, layout kernels outside attention, loss and AdamW.

Within 2% of the fastest median it prefers a smaller workspace. This is a local kernel decision. Measure the whole training step for your workload.

Read the first JSON line or `Decoder.attention` for the selected backend, candidate times in milliseconds, library versions, sampled errors, workspace bytes and skip reasons.

By default, checkpointed NF4 training can use the larger of 256 MiB and the existing gate and up buffer for attention. For Qwen2.5-7B at batch one and 8,192 tokens that buffer holds 592 MiB. Attention and the MLP take turns using it. Candidate probes can still allocate temporary memory at startup. Set `--workspace-mib` to enforce an exact cap. With the flag omitted, resume keeps the checkpoint's previous budget.

A zero workspace cap favors the native kernel. CUTLASS requires sequence lengths divisible by 32 in this build. The cuDNN loader avoids mixing conflicting DLL versions in one process. Use a fresh interpreter for native training.

Pin the backend for a fixed experiment. Use `--backend native` to resume a BF16 Flash checkpoint written before automatic selection. The separate `--tune` option controls cuBLASLt projections.

### Speed up repeated runs

Rebuild the native library after upgrading. Keep `--bf16 --flash --backend auto --tune` for training runs that share a shape. The first run profiles the available kernels. The next run reuses the attention winner and the positions of successful GEMM candidates in the local heuristic list.

The CLI stores small JSON files under `%LOCALAPPDATA%/swage/kernels` on Windows. Python callers can pass `kernel_cache=Path("cache")` to `Decoder`. The Python API defaults to no cache. Use an empty directory to refresh the choices after changing power settings or moving to a different workload.

The key covers the GPU UUID, CUDA driver API and runtime versions, library versions, native build timestamp and size, shape, precision, graph and workspace settings. Cache files contain no model tensors. A hit still builds a compatible attention plan and checks the selected vendor kernel against native forward and backward samples. Swage queries [cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html) again and tries the saved slot in the new list. Missing candidates trigger profiling.

Check `profile.cache`, `attention_reused`, `projections_reused`, `selection_s`, `weights_s` and `capture_s` in the training JSON or `Decoder.profile`. A hit means a matching cache file was read. The reuse fields show which parts succeeded. Attention timings are null when profiling was skipped. CUDA Graph capture time appears after the first replay.

For [safetensors](https://github.com/safetensors/safetensors) shards containing only BF16 values, Swage validates the file layout and uses read-only memory mapping. It checks the frozen BF16 tensors for nonfinite values on the GPU before training. Mixed shards use the standard reader. The CLI also fingerprints input files for resume checks, which costs extra time on large checkpoints.

### Tune a larger adapter

The example below assumes the same PowerShell setup and JSONL files as the first experiment. Supply a local [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) directory with the same three filenames as the 135M model.

```powershell
uv @uvArgs native/train_lm.py data/SmolLM2-1.7B @pairs data/large --base-id HuggingFaceTB/SmolLM2-1.7B --rank 4 --length 32 --lr 0.0001 --bf16 --flash --tune
```

We also tested [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6). Change both the directory and `--base-id` when switching models.

### Fine-tune Qwen2.5 at 2,048 tokens

Download the config, tokenizer JSON, safetensors index and both weight shards for [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B/tree/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b) or [Qwen2.5-Coder-3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B/tree/09d9bc5d376b0cfa0100a0694ea7de7232525803). Keep the original filenames together. The example uses the same PowerShell session as the first experiment. Replace the two JSONL paths with your own data.

```powershell
$name = 'Qwen2.5-3B'
uv @uvArgs native/train_lm.py "data/$name" data/train.jsonl data/valid.jsonl data/qwen-run --base-id "Qwen/$name" --rank 4 --batch 1 --length 2048 --bf16 --flash --checkpoint-blocks --tune
```

Tuning uses an 8 MiB workspace plus temporary buffers. It runs once per process without updating weights. The tuning record reports elapsed time and the number of selected plans. Tuning can cost more than it saves on short runs. Keep the same flags when resuming. A cache miss on restart can select different kernels.

[See the BF16 benchmarks](../SWAGE-BENCH.md#long-context-training) for measured times, loss changes and GPU memory. Validate on your own data before committing to a longer run.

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

Only the optional comparison and export verification scripts require PyTorch. By default, the verification script compares mixed precision or FlashAttention exports in FP32 and reports the original training loss separately.

A 3B FP32 reload can exceed 12 GB even when BF16 LoRA fits. For a LoRA export, add `--bf16` to reload both sides in BF16 with a sliced output head. The absolute validation loss tolerance is 0.1 in that mode and 0.0001 in FP32. [The results](../results/swage-lm-validation.json) include both the native loss and the loss after a separate Transformers or PEFT reload.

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

### Compare NF4 engines

Use the same Qwen2.5-7B directory and pinned [UIT-VSFC files](#reproduce-startup-and-validation-runs) for all three engines. The memory sampler needs Windows GPU performance counters and NVML. Run one engine at a time with fresh output files. The reference dependencies below match the Windows experiment. Swage uses the small native environment from the first example.

```powershell
$rev7 = 'd149729398750b98c0af14eb82c78cfe92750796'
$q7 = 'data/Qwen2.5-7B'
$control = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt',
    '--index','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
    '--with','torch==2.11.0+cu128','--with','transformers==5.18.0','--with','peft==0.22.0',
    '--with','accelerate==1.16.0','--with','bitsandbytes==0.51.0','--with','triton-windows==3.6.*',
    '--with','gguf==0.19.0','--with','psutil')
$fast = $control + @('--with','torchvision==0.26.0+cu128','--with','unsloth==2026.12.11')
$env:HF_HUB_OFFLINE = '1'
$env:UNSLOTH_DISABLE_STATISTICS = '1'
$env:UNSLOTH_LORA_BASE_INT8_FROM_4BIT = '0'
$bench = @('native/compare_nf4.py',$q7,'data/vsfc')
uv @control python @bench results/local-torch.json --engine torch --base-revision $rev7
uv @fast python @bench results/local-unsloth.json --engine unsloth --base-revision $rev7
uv @uvArgs @bench results/local-swage.json --engine swage --base-revision $rev7
uv run --no-project python native/report_nf4.py results/local-torch.json results/local-unsloth.json results/local-swage.json
uv @control python native/check_nf4.py
uv @control python native/check_qwen3.py --base data/Qwen3-1.7B
uv @control python native/check_lm_export.py data/nf4-demo data/words/valid.jsonl --base $q7 --length 512 --batch 2
```

To measure next-token loss on real text, use `--capacity --packed-text`. The runner joins distinct Vietnamese reviews with an end-of-sequence token. It chooses test documents before shuffling training data. For 4K and 8K it scores the same 8,192 held-out targets before and after training. This measures language modeling on short documents packed together. It does not test long-range retrieval.

```powershell
$work = @('--base-revision',$rev7,'--capacity','--packed-text','--length','4096','--steps','7','--seed','19','--adapter-seed','42')
uv @fast python @bench results/text-unsloth.json --engine unsloth @work --max-shared-mib 2048
uv @uvArgs @bench results/text-swage.json --engine swage @work --max-shared-mib 4096 --host-checkpoints --async-checkpoints --host-embeddings --host-layers 6
uv run --no-project python native/report_nf4.py --packed-pairs results/text-unsloth.json results/text-swage.json
```

Repeat with fresh filenames for data and adapter seeds `37,43` and `73,44`. Pass all six files for one length to `--packed-pairs`. Use 17 host layers for 8K. The shared memory guard includes pinned buffers on Windows. The reference used a 2 GiB guard and swage used 4 GiB to fit the pinned transfers.

Add `--capacity --length 4096 --steps 7` to each benchmark command with new filenames for a synthetic speed and memory test. This uses one sequence, block checkpointing and 256-position output tiles. Add `--steps 32 --validation-size 8` for the short timing repeat without `--capacity`. The reporter checks identical adapter and batch hashes, settings, finite losses, timing totals and validation scores. It reports per-class recall, the median and 95th percentile of step time and the best validation steps. Keep `--host-embeddings`, `--graph` or `--trace` Swage experiments separate from matched results.

To repeat the fixed native measurements, append `--backend native --no-tune --steps 8 --validation-size 8`. Use a new output file for each configuration. The earlier separate gradient cast is available only in historical results. Build with `-Vendor` for automatic cuDNN and CUTLASS selection.

### Repeat the three-engine comparison

On the single-GPU Windows test host, use PowerShell 7, the vendor build, a local model and the pinned UIT-VSFC data above. Start each sweep with a new directory. The [runner](bench_nf4.ps1) uses uv and the local GPU lock if available. Workers run sequentially at below-normal priority.

```powershell
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/short -Vsfc data/vsfc
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/context -Length 2048 -Steps 7
$files = (Get-ChildItem results/short -Filter '*.json').FullName
uv run --no-project python native/report_nf4.py --rotated @files
```

The runner rotates Swage, PyTorch and Unsloth through all three slots. The default is 34 updates, including four warmup steps. Seven steps are useful for memory checks only. The reporter withholds a ranking if there are fewer than 30 post-warmup steps or the warm order changes. It rejects mixed settings, changed hashes, incomplete rounds or a repeated slot. If an engine fails, the runner stops scheduling it and keeps the completed runs.

Use the same arguments with `-Resume` after an interruption. The runner skips existing files with matching round, slot, engine, revision, length and step count. The reporter checks source and batch hashes across the full set. Use a new directory to retry a recorded failure.

The source hash covers the configuration, tokenizer, shard map and weights. Hashing can warm the filesystem cache. It runs before worker timing. The worker reports setup, first update, throughput including supervised tokens, wall time, device telemetry and per-process shared and dedicated memory. Explicit projection tuning time is available for Swage. The controls can compile during the first update.

### Investigate a slow update

On a shared Windows desktop, add `-MaxSharedMiB 2048` to stop a worker after ten seconds above 2 GiB of shared GPU memory. The default is unlimited. This check requires Windows process memory counters. Missing samples reset the timer. The runner records partial capacity steps, marks the trial incomplete and continues with the remaining engines. An interrupted trial cannot enter a ranking.

The 4K command runs three rounds. The 8K command uses `-Screen` to run each engine once without a speed ranking. Each worker runs at below-normal priority.

For a shared GPU, pass `-GpuLock` with the path to a Bash scheduling script or set `SWAGE_GPU_LOCK`. The runner uses Git Bash to call the script with `uv` and its arguments. It requests a heavy slot for long contexts through `GPU_LOCK_WEIGHT`. Without a script the runner launches `uv` directly.

```powershell
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/check4k -Length 4096 -Steps 7
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/check8k -Length 8192 -Steps 7 -Screen
uv run --no-project python native/report_nf4.py --diagnose results/check4k/s7-4096-r1-swage.json
```

The [reporter](report_nf4.py) flags individual updates above twice the median after warmup. It retains every timing. It uses recorded start times to match GPU samples to optimizer updates. For older synthetic runs without validation, the timeline is approximate. The reporter refuses to guess the gaps between validation passes.

The `overlap` list also flags any step with at least two readings and median activity of 25% or higher on another process's busiest GPU engine. This heuristic includes warmup. It can catch sustained load even when the whole run slows down. It never changes the reported throughput.

`update_cpu_s` measures process CPU time during each update. The Windows engine counters show the busiest engine for the worker and the highest individual reading from another process. Counters can be missing. They can cover different engines and do not add up to device utilization. A sample close to a step boundary can also include earlier activity.

[Device memory activity](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) measures how often the GPU accesses memory. The dedicated and shared byte counters measure how much memory the process holds. Use both when checking a slowdown. These counters alone cannot identify the responsible kernel.

### Compare NF4 expansion kernels

Use a Visual Studio developer PowerShell with nvcc on PATH. This example targets the RTX 3060. The comparison uses the archived shared-memory decoder as a reference.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
git show eef450d:native/nf4.cuh | Set-Content -Encoding ascii build/nf4_previous.cuh
nvcc -std=c++17 -O3 -arch=sm_86 -Ibuild native/bench_nf4_expand.cu -lcublas -o build/expand.exe
./build/expand.exe
```

The program compares BF16 output bits and exits with an error on a mismatch. Each row contains 12 pairs of CUDA event timings in milliseconds, with the reference first in each pair. Execution order alternates. Each timing averages 20 kernel launches after five warmups per kernel. These measurements exclude transfers and matrix products.

### Inspect NF4 projection costs

Add `--trace` to a Swage benchmark to record the last update. The resulting `projection_ms` separates forward, block recomputation and input gradients. `gate_up` covers two weight matrices in a single product. Use separate runs without instrumentation for speed measurements.

The paired gate experiment needs a special build and an explicit tile size. It keeps the output head, down projection and attention kernels unchanged. Use this build only for reproduction. Standard builds omit the experimental kernel.

```powershell
pwsh -File native/build.ps1 -Arch sm_86 -Vendor -ExperimentalNF4
uv @uvArgs native/check_nf4_gemm.py results/local-gate-check.json
$fixed = @('--base-revision',$rev7,'--engine','swage','--steps','34',
           '--validation-size','8','--backend','native','--no-tune')
uv @uvArgs @bench results/local-stage.json @fixed
uv @uvArgs @bench results/local-64.json @fixed --experimental-gate 64
uv @uvArgs @bench results/local-192.json @fixed --experimental-gate 192
uv run --no-project python native/report_nf4.py --gate-pairs results/local-stage.json results/local-192.json

$check = @('--base-revision',$rev7,'--engine','swage','--steps','256',
           '--validation-size','256','--backend','native','--no-tune')
uv @uvArgs @bench results/local-wide256.json @check --experimental-gate 192
uv @uvArgs @bench results/local-stage256.json @check
uv run --no-project python native/report_nf4.py --gate-pairs results/local-wide256.json results/local-stage256.json
pwsh -File native/build.ps1 -Arch sm_86 -Vendor
```

Pass each pair of files together. Both orders work. The reporter checks the model, batches, initial adapter, attention backend and training settings. It keeps shorter timings separate from the 256-step validation experiment.

For an experimental training run, add `--nf4 --experimental-gate 192` to the pretrained LoRA command in `train_lm.py` before restoring the standard build. Keep the same tile size on resume. The trainer records it in the checkpoint and metrics. The export checker also needs the experimental build to reproduce the native loss.

Both variants need the batch times sequence length to divide evenly into tiles. The feed-forward width must be divisible by 32. They use GPU embeddings. The [numerical check](check_nf4_gemm.py) compares the forward output and input gradient with a dense reference on a small decoder. It recovers adapter gradients from consecutive Adam first moments and checks both moments, adapter weights, logits and loss over eight updates.

### Compare training backends

Build with `-Vendor` and run [compare_sdpa.py](compare_sdpa.py) with the reference environment above. Each engine gets a separate process to avoid cuDNN DLL collisions. The monitor uses Windows NVML on a single physical GPU. Pick new JSON paths. Add `--rounds 2` to reverse the order on the second pass.

```powershell
$smol = 'effd688a12921b4cc83e3312b6feb579f70f9c71'
$qwen = '3aab1f1954e9cc14eb9509a215f9e5ca08227a9b'
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/auto4k.json --base-revision $smol --length 4096 --engines torch compact offload auto
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/repeat4k.json --base-revision $smol --length 4096 --engines compact torch
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/auto8k.json --base-revision $smol --length 8192 --engines compact torch offload
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/qwen2k.json --base-revision $qwen --length 2048 --engines torch auto
```

The JSON records two memory measurements. `dedicated_peak_bytes` uses the Windows GPU Process Memory counter for the worker PID. If the counter is unavailable this field is null. `sampled_peak_delta_bytes` uses device-wide NVML samples relative to the reading before each worker started. Both methods can miss short peaks.

For Swage, `auto`, `compact` and `offload` all profile attention. They select `gpu`, `bf16` and `host` activation storage respectively. You can include `native`, `cudnn` and `cutlass` after `--engines` to force each training backend. The older `compare_lm.py` harness keeps its original native backend for reproducibility.

### Reproduce startup and validation runs

Use the reference environment above, both local Qwen checkpoints, new result paths and empty cache directories. Each engine starts in its own process. Here `compact` populates the cache and `cached` repeats the same BF16 GPU settings. The cache directory is separate for each model to measure two independent first runs.

```powershell
$coder = '09d9bc5d376b0cfa0100a0694ea7de7232525803'
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/start-base.json --base-revision $qwen --length 2048 --kernel-cache build/test-base --engines torch compact cached
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/repeat-base.json --base-revision $qwen --length 2048 --kernel-cache build/test-base --engines cached torch
uv @ref native/compare_sdpa.py data/Qwen2.5-Coder-3B results/start-coder.json --base-revision $coder --length 2048 --kernel-cache build/test-coder --engines compact cached torch
```

For the longer run, place the pinned [UIT-VSFC](https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/tree/c572aed01a811a1dbc68e9aed9f9e684980a10a2) `train.csv` and `valid.csv` files under `data/vsfc`. Keep the original bytes. The reader checks the two file hashes. Each update trains on four prompts of up to 48 positions, with one supervised label each.

```powershell
$quality = @('--length','48','--steps','256','--vsfc','data/vsfc','--engines','torch','compact')
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/quality-base.json --base-revision $qwen @quality
uv @ref native/compare_sdpa.py data/Qwen2.5-Coder-3B results/quality-coder.json --base-revision $coder @quality
```

The [results](../SWAGE-BENCH.md#startup-and-validation) include separate workers for each control. Use `--engines torch` and `--engines compact` with distinct files to run them separately. Verify matching `batches_sha256` values before comparing. The validation task measures label prediction on Vietnamese student feedback. It does not test general conversation or code generation.

### Reproduce long-context measurements

The [long-context results](../SWAGE-BENCH.md#long-context-training) identify the model revisions, rounds and steps. The checkpointed PyTorch control uses SDPA, non-reentrant block checkpointing, CUDA Graphs and the same 256-token loss slices. The standalone kernel benchmark compares an attention forward and backward pass against the older FP32 implementation with CUDA events. Run these from the repository root. Swap the two names in `$engines` to run Swage first. Use a new result path on each run.

```powershell
pwsh -File native/build.ps1 -Arch sm_86 -BenchFlash
./build/native/bench_flash.exe
$opts = @('--bf16','--ranks','4','--loss-tolerance','0.1','--rounds','1','--steps','7')
$engines = @('--engines','torch_checkpoint_graph','native_flash_checkpoint_tuned')
uv @ref native/compare_lm.py data/Qwen2.5-3B results/local-qwen.json --length 2048 --base-revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b @opts @engines
uv @ref native/compare_lm.py data/SmolLM2-1.7B results/local-smol.json --length 4096 --base-revision effd688a12921b4cc83e3312b6feb579f70f9c71 @opts @engines
```

To check the small adapter export example on Qwen2.5, use the uppercase pairs generated above and run the following in the same session.

```powershell
uv @uvArgs native/train_lm.py data/Qwen2.5-3B @pairs data/qwen-demo --base-id Qwen/Qwen2.5-3B --rank 4 --batch 2 --length 512 --bf16 --flash --checkpoint-blocks --lr 0.0001
uv @ref native/check_lm_export.py data/qwen-demo data/words/valid.jsonl --base data/Qwen2.5-3B --length 512 --batch 2 --bf16
```

### Reproduce the earlier BF16 benchmarks

The original short-context results used commit `f0dfd84`. Rebuild that revision to reproduce its FP32 attention behavior.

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
