# Benchmark reproduction for swage-cuda

Use this guide to reproduce the multi-engine comparisons and kernel experiments reported in [SWAGE-BENCH.md](../SWAGE-BENCH.md). For everyday installation, training, and generation, read [LLM.md](LLM.md).

## Reference environment

Use a separate CUDA environment for PyTorch, PEFT, bitsandbytes, and Unsloth. Keep the native `swage-cuda` environment free of PyTorch. The commands below run from the repository root in PowerShell 7.

```powershell
$base = 'data/SmolLM2-135M'
$rev = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
$uvArgs = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt','python')
$ref = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt',
    '--index','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
    '--with','torch==2.11.0+cu128','--with','transformers==5.18.0','--with','peft==0.22.0',
    '--with','accelerate==1.16.0','--with','lightning-fabric==2.6.1','python')
```

## Paired 8K QLoRA across 2.10M tokens

Use the vendor build on Windows with Qwen2.5-7B at revision `d149729398750b98c0af14eb82c78cfe92750796`. Prepare the Vietnamese Wikipedia split with [prepare_wiki.py](prepare_wiki.py). Run each 64-step segment with [paired_nf4.py](paired_nf4.py).

```powershell
$q7 = 'data/Qwen2.5-7B'
$splits = 'data/wiki-vi-20231101/split'
$common = @('--seed','19','--adapter-seed','42')
foreach ($stop in 64,128,192,256) {
    uv @uvArgs native/paired_nf4.py $q7 $splits runs/swage-19 "results/swage-19-$stop.json" @common --engine swage --until $stop --host-layers 12 --stream-embeddings
}
```

Repeat with `--seed 37 --adapter-seed 43` and run the Unsloth control with `--engine unsloth` in the reference environment. Verify all 16 segment files with [report_paired_nf4.py](report_paired_nf4.py).

## Reproduce the comparisons

```powershell
uv @ref native/check_lm_export.py data/tuned data/words/valid.jsonl --base $base --length 32 --batch 2
uv @ref native/compare_lm.py $base results/local-lm.json --base-revision $rev
uv @ref native/compare_lm.py data/SmolLM2-1.7B results/local-large.json --base-revision effd688a12921b4cc83e3312b6feb579f70f9c71 --ranks 4 --steps 8 --length 32 --rounds 2
```

### Compare NF4 engines

Use the same Qwen2.5-7B directory and pinned [UIT-VSFC files](#reproduce-startup-and-validation-runs) for all three engines. The memory sampler needs Windows GPU performance counters and NVML. Run one engine at a time with fresh output files.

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

To measure next-token loss on real text, pass `--capacity --packed-text`. The runner joins distinct Vietnamese reviews with an end-of-sequence token. It scores the same 8,192 held-out targets before and after training.

```powershell
$work = @('--base-revision',$rev7,'--capacity','--packed-text','--length','4096','--steps','7','--seed','19','--adapter-seed','42')
uv @fast python @bench results/text-unsloth.json --engine unsloth @work --max-shared-mib 2048
uv @uvArgs @bench results/text-swage.json --engine swage @work --max-shared-mib 4096 --host-checkpoints --async-checkpoints --host-embeddings --host-layers 6
uv run --no-project python native/report_nf4.py --packed-pairs results/text-unsloth.json results/text-swage.json
```

Repeat with fresh filenames for data and adapter seeds `37,43` and `73,44`. Pass all six files for one length to `--packed-pairs`. Use 17 host layers for 8K.

Add `--capacity --length 4096 --steps 7` with new filenames for a synthetic speed and memory test. Add `--steps 32 --validation-size 8` for short timing repeats without `--capacity`. Keep `--host-embeddings`, `--graph` or `--trace` experiments separate from matched results.

### Repeat the three-engine comparison

Use PowerShell 7, the vendor build, a local model and the pinned UIT-VSFC data above. Start each sweep with a new directory. The [runner](bench_nf4.ps1) rotates swage, PyTorch and Unsloth through all three slots.

```powershell
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/short -Vsfc data/vsfc
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/context -Length 2048 -Steps 7
$files = (Get-ChildItem results/short -Filter '*.json').FullName
uv run --no-project python native/report_nf4.py --rotated @files
```

Use `-Resume` after an interruption. The reporter withholds a ranking if there are fewer than 30 post-warmup steps or if the warm order changes.

### Investigate a slow update

Add `-MaxSharedMiB 2048` on Windows to stop a worker after ten seconds above 2 GiB of shared GPU memory. For a shared GPU, pass `-GpuLock` with a Bash lock script or set `SWAGE_GPU_LOCK`.

```powershell
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/check4k -Length 4096 -Steps 7
pwsh -File native/bench_nf4.ps1 -Base $q7 -Revision $rev7 -Output results/check8k -Length 8192 -Steps 7 -Screen
uv run --no-project python native/report_nf4.py --diagnose results/check4k/s7-4096-r1-swage.json
```

The [reporter](report_nf4.py) flags updates above twice the median after warmup and steps with sustained concurrent GPU activity. It never removes slow updates from throughput totals.

### Compare NF4 expansion kernels

Run from a Visual Studio developer PowerShell with `nvcc` on `PATH`.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
git show eef450d:native/nf4.cuh | Set-Content -Encoding ascii build/nf4_previous.cuh
nvcc -std=c++17 -O3 -arch=sm_86 -Ibuild native/bench_nf4_expand.cu -lcublas -o build/expand.exe
./build/expand.exe
```

### Inspect NF4 projection costs

Add `--trace` to a swage benchmark to record the last update. The experimental fused gate build supports Q/V LoRA only and requires aligned rows.

```powershell
pwsh -File native/build.ps1 -Arch sm_86 -Vendor -ExperimentalNF4
uv @uvArgs native/check_nf4_gemm.py results/local-gate-check.json
$fixed = @('--base-revision',$rev7,'--engine','swage','--steps','34',
           '--validation-size','8','--backend','native','--no-tune')
uv @uvArgs @bench results/local-stage.json @fixed
uv @uvArgs @bench results/local-64.json @fixed --experimental-gate 64
uv @uvArgs @bench results/local-192.json @fixed --experimental-gate 192
uv run --no-project python native/report_nf4.py --gate-pairs results/local-stage.json results/local-192.json
pwsh -File native/build.ps1 -Arch sm_86 -Vendor
```

### Compare training backends

Build with `-Vendor` and run [compare_sdpa.py](compare_sdpa.py) with the reference environment above. Each engine runs in its own process to avoid cuDNN DLL collisions.

```powershell
$smol = 'effd688a12921b4cc83e3312b6feb579f70f9c71'
$qwen = '3aab1f1954e9cc14eb9509a215f9e5ca08227a9b'
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/auto4k.json --base-revision $smol --length 4096 --engines torch compact offload auto
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/repeat4k.json --base-revision $smol --length 4096 --engines compact torch
uv @ref native/compare_sdpa.py data/SmolLM2-1.7B results/auto8k.json --base-revision $smol --length 8192 --engines compact torch offload
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/qwen2k.json --base-revision $qwen --length 2048 --engines torch auto
```

### Reproduce startup and validation runs

Place the pinned [UIT-VSFC](https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/tree/c572aed01a811a1dbc68e9aed9f9e684980a10a2) `train.csv` and `valid.csv` files under `data/vsfc`. Keep the original bytes.

```powershell
$coder = '09d9bc5d376b0cfa0100a0694ea7de7232525803'
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/start-base.json --base-revision $qwen --length 2048 --kernel-cache build/test-base --engines torch compact cached
uv @ref native/compare_sdpa.py data/Qwen2.5-Coder-3B results/start-coder.json --base-revision $coder --length 2048 --kernel-cache build/test-coder --engines compact cached torch
$quality = @('--length','48','--steps','256','--vsfc','data/vsfc','--engines','torch','compact')
uv @ref native/compare_sdpa.py data/Qwen2.5-3B results/quality-base.json --base-revision $qwen @quality
uv @ref native/compare_sdpa.py data/Qwen2.5-Coder-3B results/quality-coder.json --base-revision $coder @quality
```

### Reproduce long-context measurements

```powershell
pwsh -File native/build.ps1 -Arch sm_86 -BenchFlash
./build/native/bench_flash.exe
$opts = @('--bf16','--ranks','4','--loss-tolerance','0.1','--rounds','1','--steps','7')
$engines = @('--engines','torch_checkpoint_graph','native_flash_checkpoint_tuned')
uv @ref native/compare_lm.py data/Qwen2.5-3B results/local-qwen.json --length 2048 --base-revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b @opts @engines
uv @ref native/compare_lm.py data/SmolLM2-1.7B results/local-smol.json --length 4096 --base-revision effd688a12921b4cc83e3312b6feb579f70f9c71 @opts @engines
```

### Reproduce the earlier BF16 benchmarks

The original short-context results used commit `f0dfd84`. Rebuild that revision to reproduce its FP32 attention behavior.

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
