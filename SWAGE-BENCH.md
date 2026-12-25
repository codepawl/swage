# Swage benchmark

Measured from 2026-12-19 to 2026-12-25 on one Windows 11 desktop (`RTX 3060 12 GB sm_86`, `i7-14700KF`, `64 GB DDR4-3600`). These measurements cover QLoRA training, KV-cache inference, speculative decoding (`DFlash` and `Qwen 3.5` MTP), on-policy GRPO, Streaming DiLoCo, and the Phase 1-10 serving/export suite.

## December 2026 Showcase: Phases 1-10 (RTX 3060 12 GB, 2026-12-25)

Reproduced by [`benchmarks/run_x_showcase.py`](benchmarks/run_x_showcase.py) and saved in [`benchmarks/x_showcase_2026_12.json`](benchmarks/x_showcase_2026_12.json) (commit `6161471`, `CUDA 13.5`, `vendor_build=true`, `torch_imported=false`, `python_runtime=false`).

### 1. Zero-Python binary & startup

| Artifact | Value |
| --- | ---: |
| `swage.exe` | `15.42 MB` |
| `swage_native.dll` | `4.31 MB` |
| Total native footprint | **`19.73 MB`** |
| Cold `swage doctor --json` (incl. NF4 smoke step + device discovery) | **`377.3 ms`** |

### 2. Running 27B Dense & 35B MoE models on a 12 GB consumer GPU

| Model | Mode / Flags | Load (s) | Cold TTFT (ms) | Warm TTFT (ms) | Cached tok | Decode (tok/s) | Peak VRAM (MiB) | Peak RAM (GB) | Codeword |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen3.5-35B-A3B` (`Q4_K_M`, `20.5 GiB`) | VRAM LRU (`--n-cpu-moe 0 --kv-cache-quant q8_0`) | `39.86` | `2,562.7` | **`297.5`** | `555 / 577` | **`24.18`** | `11,298` | `37.64` | PASS (`ORION-7`) |
| `Qwen3.5-35B-A3B` (`Q4_K_M`, `20.5 GiB`) | Hybrid CPU+GPU (`--n-cpu-moe 4 --kv-cache-quant q8_0`) | `41.29` | `62,679.8` | `3,961.8` | `555 / 577` | `6.58` | `11,906` | `37.77` | PASS (`ORION-7`) |
| `Qwen3.5-27B` (`Q4_K_M`, `16.74 GB`) | `--host-layers 32 --kv-cache-quant q8_0` | `52.28` | `3,000.9` | **`807.0`** | `555 / 577` | `2.08` | `10,577` | `23.95` | PASS (`ORION-7`) |

On PCIe DDR4-3600 hardware, VRAM LRU with async prefetch beat `--n-cpu-moe 4` CPU Marlin GEMV by `3.67x` decode (`24.18` vs `6.58 tok/s`) and `13.3x` warm TTFT (`297.5 ms` vs `3,961.8 ms`).

### 3. `Qwen3.5-4B` serving features (RTX 3060 12 GB)

| Check | Result | Notes |
| --- | --- | --- |
| KV cache `bf16` (`length=2048`) | `62.96 tok/s`, `4,667 MiB` VRAM, `580.3 ms` TTFT | Baseline |
| KV cache `q8_0` (`length=2048`) | `48.09 tok/s`, `4,509 MiB` VRAM, `648.3 ms` TTFT | Saves `158 MiB` at `length=2048` |
| Prefix cache: Cold | `962.0 ms` TTFT (`cached=0 / 559`) | Full prefill |
| Prefix cache: Warm RAM | **`502.2 ms`** TTFT (`cached=555 / 576`) | `1.92x` faster vs cold |
| Prefix cache: Warm Disk (`SWAGEKV1`) | **`644.3 ms`** TTFT (`cached=572 / 576`) | `1.49x` faster **after full server restart** |
| Live Multi-LoRA swap (`qwen4b` -> `:a` -> `:b` -> `qwen4b`) | `185.0 / 165.1 / 154.4 / 118.3 ms` | Full HTTP completion per request, zero base reload |
| `POST /v1/embeddings` (`2` inputs) | **`57.2 ms`** (`dim=2560`, unit L2 norms `[1.0, 1.0]`) | Mean-pooled normalized hidden states |
| `POST /v1/rerank` (`2` docs) | **`50.9 ms`** (top doc `0.9115` vs `0.5160`) | Cosine similarity ranking |

### 4. Zero-Python training, merge & GGUF export chain

- **`Qwen3.5-4B` optimizer compare** (`--length 256 --rank 8 --targets q_proj,v_proj --epochs 1 --rslora --lr-schedule cosine --nf4`):
  - `adamw`: `8.02 s`, `8.55 tok/s`, `best_loss=1.7574`, `6,024 MiB` peak VRAM.
  - `adamw8bit`: `8.33 s`, `7.79 tok/s`, `best_loss=1.1474`, `5,937 MiB` peak VRAM (`-87 MiB`).
- **`Qwen3.5-0.8B` full zero-Python chain** (`train -> merge -> export-gguf -> generate`):
  - `swage train` (`adamw8bit`): **`2.61 s`**
  - `swage merge --dtype bf16`: **`12.07 s`**
  - `swage export-gguf --quant q4_k_m`: **`2.74 s`** (`501.6 MB` standalone GGUF)
  - `swage generate` on exported GGUF: **`1.73 s` wall**, **`73.49 tok/s`** (`"What is 6 * 7? 6 * 7 = 42."`)

Two real bugs were uncovered and fixed during this benchmark run: `qwen35_save_checkpoint` trying to read FP32 moments under `--optim adamw8bit` (`rust/src/train.rs`), and `swage export-gguf` missing `qwen35.ssm.*` metadata and norm/`A_log` transforms (`rust/src/export_gguf.rs`).

### 5. Real 2-GPU Linux `sm_89` verification & 24 GB resident 27B (Modal `2x NVIDIA L4`, 2026-12-25)

Reproduced by [`benchmarks/modal_verify_2gpu.py`](benchmarks/modal_verify_2gpu.py) and saved in [`benchmarks/modal_2gpu_2026_12.json`](benchmarks/modal_2gpu_2026_12.json) (`CUDA 12.4.1`, `vendor_build=false`, `torch_imported=false`, `python_runtime=false`).

| Check | Result | Notes |
| --- | --- | --- |
| Linux `sm_89` native build | `swage` `18.47 MB`, `libswage_native.so` `3.54 MB` | CUDA `39.1 s`, Rust release `60.8 s`, all 5 multi-GPU exports present |
| `swage doctor --json` (GPU 0 & 1) | `ok=true` on both `NVIDIA L4` (`23,712 MiB` each) | Real hardware P2P reported: GPU 0 `peer_access=[1]`, GPU 1 `peer_access=[0]` |
| `phase10_two_gpu_peer_copy_and_stage_split_parity` | **PASS** (`max_diff=0.000000e0`) | Real cross-GPU `peer_copy_f32` roundtrip + 2-card stage split |
| Full Linux CUDA `cargo test` | **`150/150` passed** (`27.51 s`, `0` skipped) | `--test-threads=1` on `2x L4` |
| `swage plan Qwen/Qwen3.5-27B --devices 0,1` | Split 64 layers: GPU 0 `[0, 32)`, GPU 1 `[32, 64)` | Balanced across `2x L4` |
| `Qwen3.5-0.8B` `train` `1gpu_baseline` | `7.66 s` train (`64` steps, `42.86 s` wall incl. first load) | `init_valid_loss=5.20 -> best=2.37` |
| `Qwen3.5-0.8B` `train --devices 0,1 --sync-mode exact-ddp` | **`4.73 s` train** (`6.74 s` wall, **`1.62x`** train speedup) | `32` syncs, `512.7 ms` sync, `21.1 MB` sent/recv, `worker_1/` isolated |
| `Qwen3.5-0.8B` `train --devices 0,1 --sync-mode diloco --diloco-sync-every 4` | **`4.17 s` train** (`6.31 s` wall, **`1.84x`** train speedup) | `8` syncs, `100.8 ms` sync (`91.5 ms` overlap saved), `5.75 MB` sent/recv |
| `Qwen3.5-27B` (`Q4_K_M`, `15.59 GB`, 100% resident on `1x L4 24 GB`, `--no-think`) | Load `25.95 s`, Cold TTFT `4,707.4 ms` (`8.15 tok/s`), **Warm TTFT `686.5 ms`** (`8.29 tok/s`) | `cached=1,507 / 1,553` (**`6.86x`** faster TTFT vs cold), `15,841 MiB` peak VRAM |

Two real multi-GPU CLI bugs were fixed prior to this run: isolating non-primary shard output directories (`rewrite_worker_output_args` in `rust/src/multi_gpu.rs`) and stripping duplicate launcher flags when re-spawning worker processes (`rust/src/main.rs`). Total Modal spend for the full run and Stage 4 `--no-think` re-probe was `$0.65`.

---

## v0.4.0 Public Benchmark Suite (2026-12-23)

All runs below used the published Windows release binary [`Swage 0.4.0`](https://github.com/codepawl/swage/releases/tag/v0.4.0) (`swage-windows-x64.zip`, SHA-256 `f23618d016e2b0c7ad98c53af575cce63ffda2688d1e5b5461d1a370dc79c3f6`) on one RTX 3060 12 GB (`driver 621.47`, `Windows 10.0.26300`).

We locked `protocol.json` before running any held-out evaluation. Prompts collapsed whitespace to one line across both engines. We used `max_new_tokens=384` and `length=768` after 20-item dev calibration probes.

We replaced Countdown with numeric `EleutherAI/hendrycks_math` Levels 2 to 4 (2,884 eligible train, 2,084 eligible test, `L2=61`, `L3=64`, `L4=75`). Unmodified `swage v0.4.0` supports only four built-in verifiers (`math`, `json`, `exact`, `contains`), and those cannot check Countdown equations without shortcuts. Both `openai/gsm8k` and `math_num` contain 400 train, 20 dev, and 200 held-out test items with zero prompt overlap.

### A1: Held-out GRPO quality (`N=200`, strict `math` verifier)

We pre-registered `final` (saved to `best/` when no validation set runs, or evaluated from the run folder) as the official held-out checkpoint. Exact two-sided McNemar compares each trained adapter against the base model on the same 200 prompts.

| Track | Run | Strict pass@1 | Wilson 95% CI | Truncated | Format misses | Mean tok | Eval tok/s | Opt steps | Train wall (s) | Rollout tok/s |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B` / `MATH-num` | Base (`mtp k=2`) | 40/200 (20.0%) | [15.1, 26.1]% | 160 | 0 | 370.9 | 116.49 | n/a | n/a | n/a |
| `Qwen3.5-4B` / `MATH-num` | `swage` MTP `s42` | 40/200 (20.0%) | [15.1, 26.1]% | 160 | 0 | 371.7 | 81.23 | 3/12 | 1,054.4 | 67.55 |
| `Qwen3.5-4B` / `MATH-num` | `swage` MTP `s19` | 64/200 (32.0%) | [25.9, 38.8]% | 136 | 0 | 361.7 | 86.93 | 9/12 | 1,307.6 | 66.68 |
| `Qwen3.5-4B` / `MATH-num` | `swage` No-MTP `s42` | 69/200 (34.5%) | [28.3, 41.3]% | 130 | 0 | 358.4 | 80.22 | 4/12 | 1,831.2 | 38.16 |
| `Qwen3.5-4B` / `GSM8K` | Base (`mtp k=2`) | 149/200 (74.5%) | [68.0, 80.0]% | 42 | 0 | 297.3 | 116.18 | n/a | n/a | n/a |
| `Qwen3.5-4B` / `GSM8K` | `swage` MTP `s42` | 140/200 (70.0%) | [63.3, 75.9]% | 55 | 0 | 323.5 | 78.73 | 7/12 | 717.6 | 64.69 |
| `Qwen3-8B` / `GSM8K` | Base (`dflash k=7`) | 170/200 (85.0%) | [79.4, 89.3]% | 8 | 3 | 222.6 | 140.61 | n/a | n/a | n/a |
| `Qwen3-8B` / `GSM8K` | `swage` DFlash `s42` | 170/200 (85.0%) | [79.4, 89.3]% | 8 | 3 | 222.6 | 113.90 | 0/8 | 161.8 | 84.26 |

Key paired exact McNemar results:

- On `Qwen3.5-4B` / `MATH-num`, `swage` MTP `s19` gained 24 solved problems over base (`a_only=3`, `b_only=27`, `p=8.43e-6`).
- On `Qwen3.5-4B` / `MATH-num`, `swage` No-MTP `s42` gained 29 solved problems over base (`a_only=4`, `b_only=33`, `p=1.08e-6`).
- On `Qwen3.5-4B` / `MATH-num`, `swage` MTP `s42` stayed flat at 40/200 (`a_only=11`, `b_only=11`, `p=1.00`). Nine of 12 steps had zero reward variance.
- Enabling built-in MTP on `MATH-num` sped up live GRPO rollouts by `1.77x` (`67.55` vs `38.16 tok/s`) and cut wall time by `1.74x` (`1,054.4s` vs `1,831.2s`).
- On `Qwen3.5-4B` / `GSM8K`, `swage` MTP `s42` dropped from 149/200 to 140/200 (`a_only=21`, `b_only=12`, `p=0.1628`). Truncations rose from 42 to 55 under the 384-token cap.
- On `Qwen3-8B` / `GSM8K`, all 8 training steps had zero reward variance (`optimizer_steps=0`). DFlash still ran 64 rollouts in `161.8s` at `84.26 tok/s` (`4.60 tokens/verify`).

### A2: Matched 4-step GRPO head-to-head (`swage v0.4.0` vs Unsloth 2026.12.11 + TRL 1.20.0)

Both engines ran 4 steps, 2 prompts per step, group size 4 (32 rollouts total), rank 8, alpha 8, `lr=5e-5`, `beta=0.02`, `max_new_tokens=384`, `length=768`, and seed 42.

| Pair | Engine | Wall (s) | Import / load (s) | Step 1 / 2 to 4 (s) | Rollout tok/s | Opt steps | Peak VRAM (MiB) | WDDM shared delta (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-4B` / `MATH-num` | `swage` MTP `k=2` | 374.4 | n/a (`~5s`) | n/a | 41.77 | 2/4 | 9,003 | 309.5 |
| `Qwen3.5-4B` / `MATH-num` | `swage` No-MTP | 410.8 | n/a (`~5s`) | n/a | 40.12 | 4/4 | 7,995 | 156.0 |
| `Qwen3.5-4B` / `MATH-num` | Unsloth + TRL | 330.7 | 43.3 / 15.4 | 155.8 / 33.1 | 46.94 | n/a | 8,681 | 943.2 |
| `Qwen3-8B` / `GSM8K` | `swage` DFlash `k=7` | 84.9 | n/a (`~5s`) | n/a | 88.74 | 0/4 | 11,847 | 175.0 |
| `Qwen3-8B` / `GSM8K` | `swage` No-DFlash | 150.5 | n/a (`~5s`) | n/a | 43.93 | 0/4 | 11,898 | 145.9 |
| `Qwen3-8B` / `GSM8K` | Unsloth + TRL | 209.6 | 12.4 / 18.1 | 56.2 / 36.4 | 38.07 | n/a | 9,989 | 1,330.6 |

`swage` DFlash finished `Qwen3-8B` `2.47x` faster than Unsloth + TRL (`84.9s` vs `209.6s`) and cut WDDM shared spill by `7.6x` (`175.0` vs `1,330.6 MiB`). On `Qwen3.5-4B`, Unsloth + TRL finished `1.13x` faster overall (`330.7s` vs `374.4s`) and averaged `33.1s` per steady-state step because it batches the four rollouts in parallel. `swage` still rolls out one sequence at a time on `Qwen 3.5` and uses `3.0x` less WDDM shared memory (`309.5` vs `943.2 MiB`).

### Pillar B: Six edge cases on `swage v0.4.0`

1. **Zero-Python cold start and footprint:** `swage-windows-x64.zip` is `4.96 MiB` (`13.42 MiB` unpacked). Under `PATH=C:\Windows\System32;C:\Windows` with Python hidden, unzip took `0.05s`, `swage doctor` took `0.74s` (`python_runtime: false`, `torch_imported: false`), and cold `Qwen3.5-4B` generation took `4.12s`. This host installs CUDA `13.5`, so the CUDA 12 binary fetched `nvidia-cublas-cu12 12.9.2.10` (`735.5 MiB` cached) in `12.43s`. The first download attempt dropped at `224/527.5 MB`. For comparison, `unsloth-venv` occupied `4.82 GiB` (`89` packages) and took `60.46s` cold (`7.23s` warm) just to import.
2. **Greedy verbatim and stochastic speculative decode:** At `temperature=0.0`, `Qwen3.5-4B` MTP matched `4/5` prompts verbatim (`1.40x`, `101.1` vs `72.3 tok/s`). `Qwen3-8B` DFlash matched `4/5` verbatim (`2.33x`, `133.4` vs `57.2 tok/s`). At `temperature=0.8` and `top_p=0.95`, `Qwen3.5-4B` MTP ran at `1.28x` (`96.8` vs `75.5 tok/s`) and `Qwen3-8B` DFlash ran at `1.88x` (`108.2` vs `57.6 tok/s`). Multi-turn `/reset` passed on `Qwen3-8B` (`COBALT-77` then `NONE`). On `Qwen3.5-4B`, turn 2 refused to repeat the codeword under sampling, and turn 3 returned `NONE` after `/reset`.
3. **Multi-domain stress test (zero cherry-picking, 2 prompts per domain, `max_new_tokens=192`):**

| Model (mode) | Code (tok/s, speedup) | JSON (tok/s, speedup) | Vietnamese (tok/s, speedup) | Prose (tok/s, speedup) |
| --- | --- | --- | --- | --- |
| `Qwen3.5-4B` (MTP `k=2`) | 121.05 (`1.65x`) | 114.55 (`1.56x`) | 83.30 (`1.14x`) | 92.55 (`1.26x`) |
| `Qwen3.5-9B` (MTP `k=2`) | 83.20 (`1.91x`) | 86.05 (`1.92x`) | 63.05 (`1.42x`) | 71.30 (`1.60x`) |
| `Qwen3-8B` (DFlash `k=7`) | 174.95 (`3.10x`) | 171.25 (`3.03x`) | 55.20 (`0.97x`) | 91.20 (`1.61x`) |

DFlash slows down slightly on Vietnamese prose (`55.20` vs `56.80 tok/s`, `0.97x`, mean accept `0.40/7`), while built-in `Qwen 3.5` MTP speeds up Vietnamese on both 4B (`1.14x`) and 9B (`1.42x`).

4. **Long context and response pressure:** `Qwen3.5-4B` MTP generated at `94.6 tok/s` (`length=1024`, `max_new_tokens=256`, `3,962 MiB` VRAM) and `98.2 tok/s` (`length=2048`, `max_new_tokens=512`, `3,996 MiB`). `Qwen3-8B` DFlash ran `1024/256` at `131.4 tok/s` (`6,881 MiB`). One `Qwen3.5-4B` GRPO step at `1024/256` finished in `53.3s` (`6,775 MiB`, `65.3 tok/s`, `2.62 tok/verify`).
5. **Untied `Qwen3.5-9B` (`248K` vocab) inside 12 GB:** NF4 SFT with `--host-embeddings` lowered validation loss from `2.7804` to `0.00024` in `18.1s` (`8,399 MiB`). Reloading the adapter with MTP returned `\boxed{42}` at `70.8 tok/s` (`8,475 MiB`, accept `2.00/2`).
6. **Cross-OS reference:** `swage-linux-x64.tar.gz` SHA-256 (`510a5b01841fb42d86c3948caf000ebcbaf73de813546f79eff417db085de56c`) matches `SHA256SUMS.txt`, and Ubuntu 24.04 + NVIDIA L4 passed `58/58` Rust GPU tests (see [Linux x64 GPU verification](#linux-x64-gpu-end-to-end-verification-nvidia-l4-2026-12-23) below).

### Concrete `v0.5.0` improvements surfaced by this benchmark

- **Merge or fuse LoRA during inference:** `swage chat --adapter` lost `19%` decode speed on `Qwen3-8B` (`140.6` to `113.9 tok/s` even with zero weight updates) and `32%` on `Qwen3.5-4B` (`116.2` to `78.7 tok/s`).
- **Batch `Qwen 3.5` GRPO rollouts:** Batching `group_size` sequences closes the steady-state gap against Unsloth + TRL (`33.1s/step`).
- **Dynamic prompt resampling (DAPO style):** Skipped zero-variance groups wasted `9/12` steps on `MATH-num s42` and `8/8` steps on `Qwen3-8B GSM8K`.
- **Write `summary.json` in the `decoder` GRPO branch:** The `Qwen3-8B` path prints JSON to stdout only.
- **Add retry and resume to Windows `cuBLAS` auto-fetch:** One first-run download dropped at `224/527.5 MB`.
- **Add `swage serve` (OpenAI-compatible HTTP + SSE + `tool_calls` + prefix cache):** Lets local agents attach directly to `swage` without Python.

### `v0.5.0` follow-up: Batched `Qwen 3.5` GRPO rollouts and DAPO resampling (2026-12-24)

We re-ran the exact `Qwen3.5-4B` / `MATH-num` 4-step protocol (`prompts_per_step=2`, `group_size=4`, `rank=8`, `alpha=8`, `targets=all`, `lr=5e-5`, `beta=0.02`, `max_new_tokens=384`, `length=768`, `seed=42`) after adding `qwen35_batch_fork`, `qwen35_decode_batch` with CUDA Graph replay, lossless small-M LoRA kernels, and `--resample-max-tries`.

| Run | Wall (s) | Rollout tok/s | Opt steps | Skipped | Resampled | Peak VRAM (MiB) | WDDM shared delta (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swage v0.4.0` No-MTP | 410.79 | 40.12 | 4/4 | 0 | 0 | 7,995 | 156.0 |
| `swage v0.4.0` MTP `k=2` | 374.35 | 41.77 | 2/4 | 2 | 0 | 9,003 | 309.5 |
| Unsloth `2026.12.11` + TRL `1.20.0` | 330.65 | 46.94 | n/a | n/a | n/a | 8,681 | 943.2 |
| `swage v0.5.0` Batched (`B=4`, `--resample-max-tries 0`) | 137.51 | 174.93 | 2/4 | 2 | 0 | 6,219 | 83.2 |
| `swage v0.5.0` Batched (`B=4`, `--resample-max-tries 3`) | 306.67 | 167.83 | 4/4 | 0 | 12 | 9,363 | 308.9 |

With fixed prompts (`--resample-max-tries 0`), batched `Qwen 3.5` rollouts finished `2.72x` faster than `swage v0.4.0` MTP (`137.51s` vs `374.35s`) and `2.40x` faster than Unsloth + TRL (`137.51s` vs `330.65s`). Rollout throughput rose `4.19x` (`174.93` vs `41.77 tok/s`), peak VRAM dropped `2,462 MiB` below Unsloth (`6,219` vs `8,681 MiB`), and WDDM shared spill dropped `11.3x` (`83.2` vs `943.2 MiB`).

With default `--resample-max-tries 3`, `swage` rescued all `4/4` optimizer steps by resampling 12 zero-variance groups across 20 total groups (80 rollouts). It still finished `23.98s` ahead of Unsloth's 8-group run (`306.67s` vs `330.65s`) with `3.1x` less WDDM shared memory (`308.9` vs `943.2 MiB`).

### Multi-turn RLM GRPO and ragged batched rollouts (2026-12-24)

We ran a controlled 3-way eval on `Qwen3.5-4B` NF4 (`RTX 3060 12 GB`, 20 held-out noisy log aggregation tasks, greedy `temperature=0.0`). Training used 16 multi-turn masked GRPO updates (`8,126 MiB` peak VRAM, zero Python runtime inside `swage`).

| Setup | Pass / N | Accuracy | Wilson 95% CI | Completion tokens | Wall time (s) | Cache ratio |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Direct 4B (`length=4608`, `max_tokens=1024`) | 0/20 | 0.0% | `[0.000, 0.161]` | 20,480 | 453.3 | 0.0% |
| Pre-GRPO RLM 4B (`max_turns=3`, `max_turn_tokens=512`) | 1/20 | 5.0% | `[0.009, 0.236]` | 21,386 | 276.5 | 45.1% |
| Post-GRPO RLM 4B (`best/` via `swage serve`) | 14/20 | 70.0% | `[0.481, 0.855]` | 7,265 | 106.2 | 42.4% |

All 20 Direct 4B runs hit the 1,024-token output limit. Post-GRPO RLM beats Pre-GRPO RLM with exact paired McNemar `p = 0.000244` (`13` wins, `0` losses). It cuts completion tokens by 66% and runs `2.60x` faster than Pre-GRPO RLM (`4.27x` faster than Direct 4B).

Ragged batched multi-turn GRPO rollouts (`B=4`) run at `135.56 tok/s` vs `72.75 tok/s` for sequential MTP (`K=2`) rollouts (`1.863x`). Peak VRAM increases by `61 MiB` (`8,241` vs `8,180 MiB`), and all 20 greedy validation turns match sequential output verbatim. `swage serve` defaults to BF16 `lm_head` when `--adapter` is set. Pass `--quantize-lm-head` to force NF4 quantization for `lm_head`.

## Paired 8K QLoRA across 2.10M tokens

swage beat Unsloth on update speed, wall speed and final test loss on both seeds. Dedicated VRAM stayed at 5.921 GB and worker RAM stayed at 3.857 GB.

We ran Qwen2.5-7B on one RTX 3060 with 12 GB. Each trajectory processed 256 batch-one updates at length 8,192 on Vietnamese Wikipedia. Every run covered 2,097,152 next-token targets across four resumed 64-step segments. Both engines used NF4 groups of 64, rank 4 alpha 4 Q/V LoRA, BF16 compute, AdamW at learning rate `0.0001` and block checkpointing. We matched model, initial adapter, batch order and held-out split hashes within each seed.

| Data, LoRA seeds | Trainer | All-step tokens/s | Warm tokens/s | Wall (s) | Peak VRAM (GB) | Peak RAM (GB) | Shared GPU (GB) | Test loss (start to end) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 19, 42 | swage | 508.5 | 509.2 | 4,307.2 | 5.921 | 3.857 | 3.012 | 1.9511 to 1.9169 |
| 19, 42 | Unsloth | 462.1 | 468.6 | 4,802.0 | 10.321 | 3.247 | 0.084 | 1.9509 to 1.9176 |
| 37, 43 | swage | 491.1 | 490.7 | 4,487.5 | 5.921 | 3.857 | 3.012 | 1.9511 to 1.9148 |
| 37, 43 | Unsloth | 464.5 | 471.7 | 4,776.5 | 10.321 | 3.247 | 0.084 | 1.9509 to 1.9151 |

Memory columns show decimal GB peaks across all four segments. Dedicated VRAM and shared GPU memory come from WDDM process samples. RAM reports the Windows process working set. Windows counts pinned transfer buffers toward shared GPU memory, which can overlap RAM. Unsloth used 0.611 GB less RAM and 4.400 GB more VRAM on both seeds.

### Step stability and segment speeds

| Data, LoRA seeds | Trainer | Segment tokens/s (1 to 4) | Median step (s) | MAD (s) | P95 (s) | Slowest step (s) | Other GPU at slowest |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 19, 42 | swage | 511.0, 502.3, 515.3, 505.7 | 16.01 | 0.12 | 16.91 | 19.05 (step 71) | 1.0% |
| 19, 42 | Unsloth | 456.0, 457.9, 460.5, 474.5 | 17.31 | 0.33 | 19.08 | 34.93 (step 129) | 1.0% |
| 37, 43 | swage | 478.8, 483.0, 496.1, 507.8 | 16.50 | 0.38 | 17.88 | 23.15 (step 42) | 16.5% |
| 37, 43 | Unsloth | 452.2, 470.5, 462.4, 473.4 | 17.35 | 0.33 | 18.29 | 35.60 (step 193) | 0.0% |

swage ran 10.0% faster on update throughput and 11.5% faster on wall time for seed 19. For seed 37, swage ran 5.7% faster on updates and 6.4% faster on wall time. Final test loss delta favored swage by `-0.00068` on seed 19 and `-0.00022` on seed 37. Perplexity dropped from 7.036 to 6.800 (seed 19) and 6.786 (seed 37) for swage. Unsloth dropped from 7.035 to 6.804 and 6.787.

The slowest Unsloth steps occurred at segment restarts (steps 129 and 193). The slowest swage step on seed 37 coincided with 16.5% concurrent GPU activity from another process. Every run verified its checkpoint, AdamW state and data cursor chain through step 256.

### What changed and limits

[swage 2c13b6b](https://github.com/codepawl/swage/commit/2c13b6b44e4fb690af85e1f384c7e5c4b6288c3f) streams frozen BF16 input embedding rows from the shard and reuses the MLP workspace at 8K. Both swage runs used `--host-layers 12 --stream-embeddings`, asynchronous BF16 host checkpoints, fixed cuDNN attention and no projection tuning. That cut peak 8K worker RAM from 5.155 GB to 3.857 GB compared with the [earlier 8K runs](#nf4-memory-and-speed-across-seeds).

The [seven-step pilot](results/swage-nf4-s18-mapped-8192-19-1.json) and its [repeat](results/swage-nf4-s18-mappedrepeat-8192-19-1.json) showed small loss drift against the previous build. These results cover two seeds and next-token cross-entropy on Vietnamese Wikipedia only. Chat, instruction following and coding quality remain untested.

See the [paired summary JSON](results/swage-nf4-s18-summary.json) for per-step records and validation blocks. Reproduce each segment with [paired_nf4.py](native/paired_nf4.py) and `--until 64`, `128`, `192` and `256`. Add `--host-layers 12 --stream-embeddings` for swage. Verify all 16 segment files with [report_paired_nf4.py](native/report_paired_nf4.py).

## Inference, speculative decoding, and RL (2026-12-22 to 2026-12-23)

All runs below used the zero-Python `swage` Rust binary on one RTX 3060 12 GB (`CUDA 13.5`). Percentages always pair with absolute counts or raw `tok/s` values.

### Standalone NF4 decode

CUDA Graph decode with fused `nf4::gemv` and `--quantize-lm-head` (`--chat --no-think`):

| Model | Mode | Decode (tok/s) | VRAM (MiB) | Notes |
| --- | --- | ---: | ---: | --- |
| `Qwen2.5-7B-Instruct` | NF4 + q-head | 62.60 | < 12,288 | Up from `52.87 tok/s` pre-graph |
| `Qwen3-8B` | NF4 + q-head | 57.59 | < 12,288 | Up from `46.00 tok/s` pre-graph |
| `Qwen3-0.6B` | NF4 + q-head | 328.69 | < 12,288 | Decoupled `head_dim`, up from `193.51 tok/s` |
| `Qwen3.5-0.8B` | NF4 + q-head | 219.78 | < 12,288 | FP32 vanilla: `84.78 tok/s` |
| `Qwen3.5-4B` | NF4 + q-head | 74.76 | 3,763 | Vietnamese prompt |
| `Qwen3.5-9B` | NF4 + q-head | 44.79 | 5,456 | Untied `lm_head`, `host_embeddings=true` |

### `Qwen3-8B` NF4 with `DFlash-b16` vs `llama.cpp b13604`

Five prompts (`--no-think`, `fb=0`) comparing `swage` NF4-64 against `llama.cpp b13604` `Q4_K_M` after Marlin Round 3 and Round 4 optimizations. All eight English runs matched vanilla greedy output verbatim (`exact=True`). On `vi 128`, `K=7` and `K=15` matched each other verbatim with one near-tie vs FP32 vanilla.

| Prompt | `swage` `K=7` (tok/s) | `llama.cpp` `K=7` | `swage` `K=15` (tok/s) | `llama.cpp` `K=15` |
| --- | ---: | ---: | ---: | ---: |
| `divisors 256` | **247.52** | 230.76 | 283.85 | 292.26 |
| `json 128` | **218.88** | 186.83 | **294.74** | 236.74 |
| `math 128` | **188.42** | 167.76 | **249.28** | 247.94 |
| `coding 128` | 171.92 | 179.82 | 208.17 | 221.27 |
| `vi 128` | **71.03** | 66.86 | **66.55** | 61.60 |

`swage` beat `llama.cpp` on `4/5` prompts at `K=7` and `3/5` prompts at `K=15`, peaking at `294.74 tok/s` (`5.08x` vanilla `58.01 tok/s`).

### `DFlash` LoRA co-adaptation (`swage train-draft`)

On `Qwen3-8B` with a rank-8 QLoRA target (`--targets all --no-think`), `swage train-draft` adapted `z-lab/Qwen3-8B-DFlash-b16` (`3.23M` params, `7.54 GB` peak VRAM, `95.4s`, `valid_loss` `5.841 -> 2.778`). On the `in_node` JSON prompt (40 tokens), acceptance rose from `0.17/7` to `2.29/7` (`32.3` to `42.3 tok/s` vs `48.1 tok/s` vanilla). With merge-on-load enabled by default (`--draft-adapter`), `json 128` ran at `125.66 tok/s` vs `120.60 tok/s` unmerged (`+5.06 tok/s`, `5.05/7` accepted).

### `Qwen 3.5` Dense built-in `--speculative mtp`

These runs used the built-in 15-tensor `mtp.*` head with contiguous Gated DeltaNet rollback and zero external draft model.

| Model | Prompt | Vanilla (tok/s) | MTP `K=2` (tok/s) | MTP `K=3/K=4` (tok/s) | Accept (`K=2`) | VRAM (MiB) | Exact |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `Qwen3.5-9B` NF4 | `code` | 45.32 | 92.92 (`2.05x`) | **102.24** (`K=3`, `2.26x`) | `83/87` | 6,224 to 6,369 | `12/12` |
| `Qwen3.5-9B` NF4 | `vi` | 43.99 | **73.66** (`1.67x`) | n/a | `53/84` | 6,224 to 6,369 | `12/12` |
| `Qwen3.5-9B` NF4 | `math` | 43.67 | **70.65** (`1.62x`) | n/a | `35/56` | 6,224 to 6,369 | `12/12` |
| `Qwen3.5-4B` NF4 | `vi` | 72.08 | 105.30 (`1.46x`) | **106.57** (`K=3`, `1.48x`) | n/a | 4,130 to 4,498 | `true` (`K=2`) |
| `Qwen3.5-4B` NF4 | `math` | 73.96 | 106.30 (`1.44x`) | **109.15** (`K=3`, `1.48x`) | n/a | 4,130 to 4,498 | `true` (`K=2`) |
| `Qwen3.5-4B` NF4 | `code` | 74.27 | 121.30 (`1.63x`) | **126.93** (`K=4`, `1.71x`) | `81/92` | 4,130 to 4,498 | 1 space diff |
| `Qwen3.5-0.8B` FP32 | `code` | 87.70 | **119.90** (`1.37x`) | n/a | n/a | < 4,096 | `true` |
| `Qwen3.5-0.8B` FP32 | `vi` | 85.80 | **88.90** (`1.04x`) | n/a | n/a | < 4,096 | `true` |
| `Qwen3.5-0.8B` FP32 | `math` | 88.20 | **109.00** (`1.24x`) | n/a | n/a | < 4,096 | `true` |

On `Qwen3.5-0.8B` NF4, `code` reached `301.23 tok/s` (`K=2`), but BF16 TensorCore verify rounding flipped close argmax tokens. Use FP32 on `0.8B` when exact parity matters.

### QLoRA SFT and on-policy `swage grpo`

| Run (RTX 3060 12 GB, NF4) | Setup | Result | Peak VRAM | Wall / Speed |
| --- | --- | --- | ---: | --- |
| `Qwen3-8B` + `DFlash-b16` GRPO | `40/20` math, `16` steps (`10` updates), `r=8` | Valid pass `13/20` (`65%`) to **`20/20` (`100%`)** | `9,899 MiB` | `268.91s`, `134.81 tok/s` (`4.99 tok/v`) |
| `Qwen3.5-4B` SFT | `24/8` JSON, `3` epochs, `r=8`, `all` (`15.24M`) | `valid_loss` `0.9940` to **`0.1123`** | `5,732 MiB` | `72.92s` (`33.9 tok/s`) |
| `Qwen3.5-4B` GRPO (`grpo_v4`) | `40/20` math, `10` steps (`9` updates), `r=8`, `all` | Valid pass `8/20` (`40.0%`) to best **`15/20` (`75.0%`)** (`11/20` final) | `5,612 MiB` | `111.67s`, `59.09` vs `48.74 tok/s` (`1.21x`) |
| `Qwen3.5-4B` GRPO (`grpo_v2` rollout) | Brief 2-line steps, `temp=0.9`, `max_new=112` | Rollout speedup only (`optimizer_steps=0`) | `6,242 MiB` | `66.57` vs `48.50 tok/s` (`1.37x`) |
| `Qwen3.5-9B` SFT smoke | `6/2` JSON, `1` epoch, `r=8`, `qv`, `host_emb` | `valid_loss` `1.0073` to **`0.3039`** | `8,366 MiB` | `8.12s` (`25.3 tok/s`) |

Reloading the `Qwen3.5-4B` SFT `best/` adapter with `--speculative mtp` produced exact target JSON at `93.7 tok/s` (`22/24` accepted, `2.83 tok/verify`, `4,376 MiB`). Reloading the `grpo_v4` `best/` adapter solved a held-out prompt at `73.2 tok/s` (`7/8` accepted, `2.75 tok/verify`, `4,307 MiB`).

### Streaming DiLoCo overlap

We measured a 4-layer `Qwen2.5-7B` geometry (`rank=16`, `all` targets, `5,767,168` LoRA params) with a simulated `50 ms` LAN RTT. Splitting updates into four BF16 fragments cut per-sync burst size from `23.07 MB` to `2.88 MB` (`8.0x`). Background overlap cut wall time from `2,019.8 ms` to `1,580.0 ms` (`1.278x`, hiding `83.3%` of simulated network latency).

### Linux x64 GPU end-to-end verification

We ran `swage` commit `10a016e` on Ubuntu 24.04.1 LTS with CUDA 12.8 (`V12.8.93`), Rust `1.100.1`, and one NVIDIA L4 (`sm_89`, `23,034 MiB` VRAM). `bash native/build.sh --arch sm_89` built `libswage_native.so` (`2.8 MB`) in `32.71s`. `swage doctor` returned `ok: true`, `torch_imported: false`, and `python_runtime: false`.

All `58/58` Rust GPU tests passed in `22.36s` with `--test-threads=1`. On `Qwen/Qwen3.5-0.8B`, NF4 decode with `--quantize-lm-head` reached `191.88 tok/s` (`decode_graph: true`). FP32 `--speculative mtp` (`K=2`) ran at `86.46 tok/s` (`35/55` accepted, `2.25 tok/verify`). A 4 train / 2 valid JSON SFT smoke (`rank=8`, `all`, `5.11M` params, 2 epochs) lowered `valid_loss` from `0.5807` to `0.0007` in `1.70s` (`55.15 tok/s`). Reloading `best/` emitted `{"name":"Bao","city":"London"}` at `99.82 tok/s` decode (`torch_imported: false`).

## NF4 memory and speed across seeds

swage finished all seven updates faster than Unsloth in each of six paired runs. It also processed more tokens per second on the last three updates in each pair. Peak dedicated VRAM stayed below 6 GB.

We ran Qwen2.5-7B on an RTX 3060 with 12 GB. Each trainer used NF4, rank 4 Q/V LoRA, BF16 compute, batch size one and block checkpointing. We matched the base, starting adapters, training batches and 8,192 held-out UIT-VSFC targets by hash. The engines quantize the base separately and start at different losses.

| Context | Trainer | Warm tokens/s | Seven updates (s) | Peak VRAM (GB) | Peak RAM (GB) | End RAM (GB) | Final loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | swage | 527.0 | 54.12 | 5.894 | 3.227 | 3.227 | 2.5123 |
| 4K | Unsloth | 499.5 | 71.49 | 8.299 | 3.238 | 2.269 | 2.5237 |
| 8K | swage | 490.4 | 117.32 | 5.862 | 5.155 | 5.155 | 2.4581 |
| 8K | Unsloth | 462.7 | 135.72 | 10.321 | 3.238 | 2.278 | 2.4686 |

Times, rates and losses are medians across three seeds. We report the largest memory reading across seeds in decimal GB. RAM means the worker's Windows working set. Dedicated VRAM comes from WDDM process samples about 100 ms apart. Brief spikes can escape sampling.

The GPU also used up to 1.317 GB and 3.244 GB of shared memory for swage at 4K and 8K. These counters can overlap RAM. We have yet to test a 6 GB card.

### Per-seed measurements

| Context | Data, LoRA seeds | swage tokens/s | Unsloth tokens/s | Change | swage loss | Unsloth loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 19, 42 | [527.0](results/swage-nf4-s17-steady-4096-19-1.json) | [492.6](results/swage-nf4-s17-unsloth-4096-19-1.json) | +7.0% | 2.5123 | 2.5237 |
| 4K | 37, 43 | [545.3](results/swage-nf4-s17-steady-4096-37-1.json) | [501.3](results/swage-nf4-s17-unsloth-4096-37-1.json) | +8.8% | 2.5164 | 2.5282 |
| 4K | 73, 44 | [515.4](results/swage-nf4-s17-steady-4096-73-1.json) | [499.5](results/swage-nf4-s17-unsloth-4096-73-1.json) | +3.2% | 2.5114 | 2.5234 |
| 8K | 19, 42 | [490.4](results/swage-nf4-s17-steady-8192-19-1.json) | [483.0](results/swage-nf4-s17-unsloth-8192-19-1.json) | +1.5% | 2.4581 | 2.4686 |
| 8K | 37, 43 | [492.0](results/swage-nf4-s17-steady-8192-37-1.json) | [462.7](results/swage-nf4-s17-unsloth-8192-37-1.json) | +6.3% | 2.4620 | 2.4727 |
| 8K | 73, 44 | [463.1](results/swage-nf4-s17-steady-8192-73-1.json) | [433.5](results/swage-nf4-s17-unsloth-8192-73-1.json) | +6.8% | 2.4579 | 2.4685 |

Warm rate divides sequence length by the median duration of steps 5 to 7. Seven-step time includes the first update and excludes initialization and evaluation. Each seed ran once per engine. Desktop activity varied, especially in the 8K Unsloth run with seed 73. The smallest lead was 1.5%. Repeated tests under controlled load can show how often that advantage holds.

### What changed

[swage b19d211](https://github.com/codepawl/swage/commit/b19d2116b4d8b68dfb8321173fec86ef16a99aec) maps each BF16 tensor on demand. It transfers untied embedding and output tables in 16 MiB slices and gathers input rows in two pinned buffers. The 4K and 8K runs streamed 4 and 14 frozen layers from RAM, respectively. Both used asynchronous checkpoints, cuDNN attention, no graphs and no projection tuning.

Peak RAM fell from 6.982 to 3.227 GB at 4K compared with the [previous eager runs](#streaming-nf4-at-4k-and-8k). At 8K it fell from 9.061 to 5.155 GB. The warm speed range across seeds narrowed from 83.6 to 29.9 tokens/s at 4K and from 34.7 to 28.9 at 8K. The 8K median slipped from 492.8 to 490.4 tokens/s. Both loading and execution settings changed. The measurements cannot isolate their individual effects.

See the [machine-readable results](results/swage-nf4-s17-summary.json) for links to the timing, memory and setup data. Run [compare_nf4.py](native/compare_nf4.py) with `--base-revision d149729398750b98c0af14eb82c78cfe92750796 --capacity --packed-text --steps 7 --length 4096 --seed 19 --adapter-seed 42`. For swage add `--engine swage --backend cudnn --no-tune --host-embeddings --host-checkpoints --async-checkpoints --host-layers 4`. Use `--engine unsloth` in the reference environment. Match runs by length with [report_nf4.py](native/report_nf4.py) and `--packed-pairs`.

### Quality after 3,145,728 tokens

After 3,145,728 training targets, Wikipedia test loss fell from 1.9642 to 1.9165. Perplexity fell from 7.129 to 6.797. Loss decreased on all eight held-out blocks. This was one swage trajectory at 4K with seed 42. The six paired runs above measure short training. We have no matched long Unsloth run.

We sampled every eleventh page of the first [Vietnamese Wikipedia shard](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.vi). We rejected a [pilot split](results/swage-nf4-s17-wiki-streams.json) with five test articles. The [final split](results/swage-nf4-s17-wiki-split.json) removes duplicate IDs and normalized text, assigns pages by ID hash and caps each article before packing. It contains 2,132 training, 39 validation and 78 test articles. Each update used 4,096 next-token targets without padding. The validation and test streams contain 16,384 and 32,768 targets.

| Updates | Training targets | Validation loss | Test loss | Tokens/s over segment |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.9610 | 1.9642 | |
| [128](results/swage-nf4-s17-long-128.json) | 524,288 | 1.9346 |  | 547.4 |
| [256](results/swage-nf4-s17-long-256.json) | 1,048,576 | 1.9222 |  | 548.0 |
| [384](results/swage-nf4-s17-long-384.json) | 1,572,864 | 1.9170 |  | 470.9 |
| [512](results/swage-nf4-s17-long-512.json) | 2,097,152 | 1.9131 |  | 491.2 |
| [640](results/swage-nf4-s17-long-640.json) | 2,621,440 | 1.9106 |  | 509.6 |
| [768](results/swage-nf4-s17-long-768.json) | 3,145,728 | 1.9091 | 1.9165 | 535.3 |

The 768 updates averaged 515.4 tokens/s. Median step time was 7.74 s, the 95th percentile was 8.96 s and the slowest step took 18.23 s. Peak dedicated VRAM was 5.894 GB and peak process RAM was 3.252 GB. Updates took 101.7 minutes. Loading, evaluation, checkpointing and training together took 105.4 minutes, excluding time in the GPU queue.

The [export check](results/swage-nf4-s17-transfer.json) matched every adapter tensor against the checkpoint and reproduced the final Wikipedia test loss. We tested the exported Wikipedia adapter on 8,192 UIT-VSFC targets. Loss fell from 2.6009 to 2.4641 at 4K and from 2.5355 to 2.4408 at 8K. We used the same review tokens at both lengths and disabled the adapter for the baseline. These tests measure next-token prediction on Vietnamese text. Chat quality and reasoning remain untested.

### Reproduce the longer run

Use the vendor build on Windows with Qwen2.5-7B at revision `d149729398750b98c0af14eb82c78cfe92750796`. Save the first shard above as `data/train-00000-of-00004.parquet`. The [preparation script](native/prepare_wiki.py) checks its SHA-256. Keep a separate state directory per experiment. Each [training segment](native/long_nf4.py) restores the adapter, AdamW moments, optimizer step and stream position. Test scores are recorded before training and at the fixed endpoint.

```powershell
$base = 'data/Qwen2.5-7B'
$envArgs = @('run','--no-project','--python','3.13','--with-requirements','native/requirements-lm.txt')
uv @envArgs --with pyarrow python native/prepare_wiki.py $base data/train-00000-of-00004.parquet data/streams
$reports = @()
foreach ($stop in 128,256,384,512,640,768) {
    $file = "long-$stop.json"
    uv @envArgs --with psutil python native/long_nf4.py $base data/streams runs/wiki $file --until $stop
    if ($LASTEXITCODE) { throw "Failed at $stop" }
    $reports += $file
}
uv @envArgs python native/report_long_nf4.py @reports
uv @envArgs python native/check_nf4_export.py $base data/streams runs/wiki long-768.json data/vsfc transfer.json
```

The [summary script](native/report_long_nf4.py) checks complete coverage and the [export script](native/check_nf4_export.py) needs the UIT-VSFC CSV files. Keep the data and adapters local.

## Streaming NF4 at 4K and 8K

swage stayed below 6 GB of dedicated VRAM in all six eager runs. It beat Unsloth on warm throughput in four pairs. Median speed at 4K was 520.7 versus 498.6 tokens/s. At 8K it was 492.8 versus 463.5 tokens/s. Median peak process RAM at 8K was 9.06 GB for swage and 3.24 GB for Unsloth.

We trained Qwen2.5-7B on an RTX 3060 12 GB. Both trainers used rank 4 Q/V LoRA, BF16 compute, NF4 groups of 64, batch one and block checkpointing. Three data and adapter seed pairs ran seven updates each. Each sequence contained Vietnamese UIT-VSFC reviews separated by EOS. We matched model, batch, held-out and initial adapter hashes within pairs. The [raw comparison](results/swage-nf4-s16-summary.json) includes timing and memory for every pair.

| Context | Trainer | VRAM GB | Shared GB | RAM GB | Warm tokens/s, median (range) | Updates (s) | Initial loss | Final loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | swage | 5.685 | 1.548 | 6.982 | 520.7 (473.6 to 557.2) | 55.00 | 2.6016 | 2.5124 |
| 4K | Unsloth | 8.299 | 0.084 | 3.237 | 498.6 (443.6 to 502.4) | 71.95 | 2.5926 | 2.5228 |
| 8K | swage | 5.538 | 3.592 | 9.061 | 492.8 (459.2 to 493.9) | 123.79 | 2.5355 | 2.4581 |
| 8K | Unsloth | 10.321 | 0.084 | 3.237 | 463.5 (462.9 to 472.6) | 134.07 | 2.5285 | 2.4685 |

Memory columns show the maximum across runs in decimal GB. VRAM is sampled dedicated memory for the worker. Windows counts pinned transfers toward shared GPU memory, which can overlap the process working set in the RAM column. A peak below 6 GB on this desktop does not guarantee a fit on a 6 GB card.

Warm speed uses the median step time of updates 5 to 7. Update time includes all seven steps and excludes setup and evaluation. Times and losses in the first table are medians across seeds. Other light desktop tasks could run concurrently. Run order was not randomized.

### Matched seeds

The target requires fewer than 6,000,000,000 dedicated bytes and higher warm throughput than Unsloth in the same pair. Links point to the complete run logs.

| Context | Data, LoRA seeds | swage tokens/s | Unsloth tokens/s | Speed change | swage loss | Unsloth loss | Target met |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4K | 19, 42 | [557.2](results/swage-nf4-s16-prefetch-4096-19-1.json) | [502.4](results/swage-nf4-s16-unsloth-4096-19-1.json) | +10.9% | 2.5124 | 2.5228 | yes |
| 4K | 37, 43 | [520.7](results/swage-nf4-s16-prefetch-4096-37-1.json) | [443.6](results/swage-nf4-s16-unsloth-4096-37-1.json) | +17.4% | 2.5171 | 2.5281 | yes |
| 4K | 73, 44 | [473.6](results/swage-nf4-s16-prefetch-4096-73-1.json) | [498.6](results/swage-nf4-s16-unsloth-4096-73-1.json) | -5.0% | 2.5123 | 2.5228 | no |
| 8K | 19, 42 | [459.2](results/swage-nf4-s16-prefetch-8192-19-1.json) | [472.6](results/swage-nf4-s16-unsloth-8192-19-1.json) | -2.8% | 2.4581 | 2.4685 | no |
| 8K | 37, 43 | [493.9](results/swage-nf4-s16-prefetch-8192-37-1.json) | [463.5](results/swage-nf4-s16-unsloth-8192-37-1.json) | +6.6% | 2.4626 | 2.4718 | yes |
| 8K | 73, 44 | [492.8](results/swage-nf4-s16-prefetch-8192-73-1.json) | [462.9](results/swage-nf4-s16-unsloth-8192-73-1.json) | +6.5% | 2.4579 | 2.4680 | yes |

We scored next-token cross-entropy on 8,192 fixed test targets at steps 0 and 7. Lower is better. swage ended with lower loss in all six eager pairs. The largest absolute gap was 0.01097. The trainers had different initial losses, even with matched adapter weights.

Each 8K run trained on twice as many tokens as its 4K counterpart. These short runs on packed reviews cannot establish long-run quality, sentiment classification accuracy or long-range retrieval.

swage completed seven updates faster in five of six eager pairs. Unsloth was faster after warmup at 4K for seed 73. During step 5 the median GPU activity from other processes was 19%.

At 8K, Unsloth won on warm speed for seed 19 and total update time for seed 37. Step 3 in the 8K seed 37 run took 34.40 seconds. The median concurrent GPU activity reported for other processes was 23.5% during that step. We retained it in the total.

### 8K CUDA Graphs follow-up

We added this test after the first eager 8K pair missed the speed target. It uses the same three Unsloth reference runs as above. Only swage enables `--graph`. The two comparisons therefore share a baseline.

| Context | Data, LoRA seeds | swage tokens/s | Unsloth tokens/s | Speed change | swage loss | Unsloth loss | Target met |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8K | 19, 42 | [434.4](results/swage-nf4-s16-graph-8192-19-1.json) | [472.6](results/swage-nf4-s16-unsloth-8192-19-1.json) | -8.1% | 2.4586 | 2.4685 | no |
| 8K | 37, 43 | [490.3](results/swage-nf4-s16-graph-8192-37-1.json) | [463.5](results/swage-nf4-s16-unsloth-8192-37-1.json) | +5.8% | 2.4621 | 2.4718 | yes |
| 8K | 73, 44 | [496.6](results/swage-nf4-s16-graph-8192-73-1.json) | [462.9](results/swage-nf4-s16-unsloth-8192-73-1.json) | +7.3% | 2.4580 | 2.4680 | yes |

With CUDA Graphs, median warm speed was 490.3 tokens/s at a maximum 5.595 GB dedicated. Graphs met both targets in two of three pairs. Median time for seven updates was 122.14 seconds versus 123.79 seconds for eager swage.

### Transfer and kernel checks

At data seed 19 and adapter seed 42 we also ran the [previous trainer](https://github.com/codepawl/swage/tree/eef450d) with host embeddings and BF16 checkpoints in RAM. The serial checkpoint run already prefetches weights. Only its checkpoint copies share the compute stream.

| Configuration | VRAM GB | Warm tokens/s | Updates (s) | Final loss |
| --- | ---: | ---: | ---: | ---: |
| [4K, previous trainer](results/swage-nf4-s16-before-4096-19-1.json) | 6.149 | 520.9 | 55.63 | 2.5130 |
| [4K, streamed weights and serial checkpoints](results/swage-nf4-s16-serial-4096-19-1.json) | 5.685 | 516.5 | 55.72 | 2.5122 |
| [4K, streamed weights and async checkpoints](results/swage-nf4-s16-prefetch-4096-19-1.json) | 5.685 | 557.2 | 52.17 | 2.5124 |
| [8K, previous trainer](results/swage-nf4-s16-before-8192-19-1.json) | 7.281 | 492.9 | 115.39 | 2.4594 |
| [8K, streamed weights and async checkpoints](results/swage-nf4-s16-prefetch-8192-19-1.json) | 5.538 | 459.2 | 123.79 | 2.4581 |

The async checkpoint run processed 7.9% more tokens per second than the serial checkpoint run. They tuned matrix kernels independently and ran under different desktop loads. A single pair cannot isolate the transfer effect.

The [NF4 expansion test](results/swage-nf4-s16-expand.json) compared two unpacking kernels on identical inputs. Warp shuffles replaced a replicated lookup table in shared memory. All outputs matched bit for bit. Across the [second run](results/swage-nf4-s16-expand-repro.json), the two largest matrices improved by about 2.9% and 1.09%, while the three smaller cases slowed down. The first run slowed the down projection by 0.46%. The microbenchmark excludes matrix multiplication and transfers.

### Reproduction

Follow the [training flags](native/LLM.md#stream-frozen-weights-from-ram) and [packed-text commands](native/LLM.md#native-4-bit-qlora) at [20ba9c6](https://github.com/codepawl/swage/tree/20ba9c635f25c38797841294e678f5d833941311). Use the vendor build, automatic kernel selection, eager execution and no packed disk cache. We used six host layers at 4K and 17 at 8K. Unsloth 2026.12.11 ran with PyTorch 2.11.0+cu128, PEFT 0.22.0 and bitsandbytes 0.51.0. The shared memory guard allowed 4 GiB when streaming weights and 2 GiB otherwise.

## NF4 memory and held-out quality

Qwen2.5-7B, rank 4 Q/V LoRA, NF4 groups of 64 and BF16 compute. We ran each setting once on the RTX 3060. We verified matching model, adapter and batch hashes for each workload in the [comparison](results/swage-nf4-s15-summary.json). VRAM and shared GPU memory are sampled per process. RAM is peak process working set and can overlap shared GPU memory.

### Vietnamese sentiment

Each of 256 updates used four UIT-VSFC prompts of 48 positions, with one supervised digit per prompt. We evaluated the final adapter on 256 test examples separate from the 256 validation examples. Positions/s includes padding and uses the median step after four warmups. Labels/s counts all 1,024 targets across all updates. Update time excludes startup and evaluation.

| Trainer | VRAM GiB | RAM GiB | Positions/s | Labels/s | Updates (s) | Correct | Test macro-F1 | Test loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [swage before](results/swage-nf4-s15-control-1.json) | 6.977 | 4.09 | 482.2 | 9.85 | 103.98 | 230/256 | 0.6167 | 0.3152 |
| [swage](results/swage-nf4-s15-tuned-1.json) | 6.567 | 4.09 | 461.1 | 9.56 | 107.14 | 230/256 | 0.6167 | 0.3152 |
| [swage, embeddings in RAM](results/swage-nf4-s15-host-1.json) | 5.552 | 5.11 | 461.9 | 9.52 | 107.60 | 229/256 | 0.6140 | 0.3149 |
| [PyTorch + PEFT](results/swage-nf4-s15-torch-1.json) | 7.333 | 2.82 | 417.8 | 8.54 | 119.97 | 231/256 | 0.6193 | 0.3123 |
| [Unsloth](results/swage-nf4-s15-unsloth-1.json) | 6.864 | 3.01 | 497.0 | 9.85 | 103.99 | 231/256 | 0.6193 | 0.3101 |

The new GPU-resident run matched all 256 training losses, final test loss and test macro-F1 of the previous trainer. Updates took 3.16 seconds longer. Total time including hashing, startup and evaluation fell from 183.14 to 174.06 seconds in this run. Startup varies with the file cache and kernel selection.

Unsloth processed the most positions per second. PyTorch and Unsloth each classified one more test prompt correctly than the GPU-resident swage runs. The optional embedding offload run got one fewer right. The automatic runs tuned kernels independently, so that difference cannot be attributed to storage alone. All trainers missed all 15 neutral examples. A single seed and this small, imbalanced test set cannot establish equivalent quality across tasks.

### What changed

The [QLoRA paper](https://arxiv.org/abs/2305.14314) describes compressing quantization constants. Here each group maximum is already a BF16 input magnitude. Storing it as BF16 saves 194.47 MiB across the 7B projections without rounding the maximum again. The output head also borrows the idle projection buffer.

We fixed cuDNN and disabled projection tuning for 34 steps. Peak VRAM went from [6.909](results/swage-nf4-s15-control-fixed-1.json) GiB to [6.720](results/swage-nf4-s15-scales-fixed-1.json) GiB with BF16 scales, then [6.560](results/swage-nf4-s15-shared-fixed-1.json) GiB with buffer reuse. Moving embeddings to RAM brought it to [5.544](results/swage-nf4-s15-host-fixed-1.json) GiB. All training losses and validation scores matched exactly. The [diagnostics](results/swage-nf4-s15-diagnostics.json) include failed attempts and numerical checks.

### 4K capacity

Seven eager updates used random next-token inputs, batch one and block checkpointing. Only three steps count toward warm speed. These runs measure capacity and throughput, with no task quality evaluation.

| Trainer | VRAM GiB | Shared GiB | RAM GiB | Ready (s) | First (s) | Positions/s | Updates (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [swage before](results/swage-nf4-s15-long-control-1.json) | 7.642 | 0.078 | 4.09 | 30.9 | 7.60 | 557.2 | 51.67 |
| [swage](results/swage-nf4-s15-long-shared-1.json) | 7.452 | 0.078 | 4.09 | 22.0 | 7.53 | 556.5 | 52.10 |
| [swage, checkpoints in RAM](results/swage-nf4-s15-long-offload-1.json) | 6.743 | 0.816 | 4.83 | 21.6 | 7.86 | 505.7 | 55.32 |
| [swage, checkpoints and embeddings in RAM](results/swage-nf4-s15-long-host-1.json) | 5.727 | 0.816 | 5.87 | 16.1 | 7.71 | 538.1 | 53.26 |
| [PyTorch + PEFT, 6 GiB shared cap](results/swage-nf4-s15-long-torch-spill-1.json) | 11.235 | 3.766 | 5.16 | 20.6 | 54.82 | 89.6 | 346.90 |
| [Unsloth](results/swage-nf4-s15-long-unsloth-1.json) | 8.071 | 0.078 | 3.01 | 52.4 | 30.70 | 494.6 | 80.08 |

Moving checkpoints to RAM left two GPU slots and pinned 756 MiB in system memory. Windows counted the pinned allocation as shared GPU memory. The mode saved 727 MiB of dedicated VRAM versus the new GPU-resident run and reduced warm throughput by 9.1%. Moving both checkpoints and embeddings to RAM saved 1.725 GiB versus the same baseline at 3.3% lower warm throughput. With only three timed steps, the faster result for both options together needs a repeat. With automatic kernel selection, the 4K losses differed slightly.

Ready time ends before initial evaluation. First is the first optimizer update. Unsloth logged block compilation before the first update finished. The 30.70 seconds include the update itself, so the timing does not isolate compilation.

The [first PyTorch run](results/swage-nf4-s15-long-torch-1.json) exceeded the 2 GiB shared memory budget for ten seconds. It peaked at 11.227 GiB dedicated and 3.766 GiB shared before completing any updates. The monitor stopped it after 42.55 seconds. We repeated the run with `--max-shared-mib 6144`. The retry measures performance under memory pressure on this desktop. It cannot isolate kernel speed.

### Repeat the comparison

Use the [vendor build and benchmark runner](native/LLM.md#native-4-bit-qlora) at [c2bd582](https://github.com/codepawl/swage/tree/c2bd582) and the [previous trainer](https://github.com/codepawl/swage/tree/e3c6c76). The reference environments used PyTorch 2.11.0+cu128, PEFT 0.22.0, bitsandbytes 0.51.0 and Unsloth 2026.12.11. Install psutil for working set measurements. Leave the packed weight cache off.

* For sentiment, use `--steps 256 --batch 4 --length 48 --validation-size 256 --test-size 256 --select-by macro_f1`. Enable `--graph` only for swage. Repeat with `--host-embeddings` for the RAM row.
* For 4K, use `--capacity --length 4096 --steps 7 --max-shared-mib 2048`. For swage, add `--host-checkpoints` and then `--host-embeddings` for the two offload runs. Use [these training flags](native/LLM.md#native-4-bit-qlora) outside the benchmark.

## Startup and replay

We ran Qwen2.5-7B on the same RTX 3060 with 1,024 distinct Vietnamese UIT-VSFC prompts. Each of 256 updates used four 48-position prompts. Each prompt supervised one sentiment digit. The [23-run breakdown](results/swage-nf4-s10-summary.json) includes all short trials, cache misses and slow updates. We checked the source, initial adapter and batch hashes across engines.

| Training configuration | Ready (s) | Updates (s) | P95 (ms) | Total (s) | Peak GiB | Labels/s | Validation macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [swage, direct](results/swage-nf4-s10-real-direct-1.json) | 15.00 | 122.46 | 534 | 186.09 | 6.974 | 8.36 | 0.6221 |
| [swage, cached NF4](results/swage-nf4-s10-real-cached-1.json) | 8.34 | 124.95 | 539 | 179.64 | 6.976 | 8.20 | 0.6221 |
| [swage, cached NF4 and CUDA Graphs](results/swage-nf4-s10-real-graph-1.json) | 8.92 | 108.47 | 448 | 158.40 | 6.978 | 9.44 | 0.6221 |
| [PyTorch and PEFT](results/swage-nf4-s10-real-torch-1.json) | 48.54 | 134.86 | 577 | 233.44 | 7.333 | 7.59 | 0.6245 |
| [Unsloth](results/swage-nf4-s10-real-unsloth-1.json) | 43.08 | 105.98 | 414 | 190.99 | 6.864 | 9.66 | 0.6272 |

Ready includes source hashing and worker setup. Total includes hashing, worker startup, updates and three validation passes on the same 256 prompts. GPU queue time is excluded. P95 uses the nearest rank over all updates. Peak memory is sampled dedicated GPU memory for the process. Labels/s divides the supervised token count by total update time.

swage finished first with a populated NF4 cache and CUDA Graphs. Unsloth spent less time on updates and used less VRAM. All three swage runs produced identical training losses at every step. Across engines the neutral class had zero F1 on ten neutral validation prompts. One run per configuration cannot establish a ranking or measure conversational quality.

Four trials with [parallel shard verification](https://github.com/codepawl/swage/commit/72ed487) cut median hashing time from 8.70 to 3.16 seconds against [the baseline](https://github.com/codepawl/swage/commit/810eb57). With [packed NF4](https://github.com/codepawl/swage/commit/1262818), the [first write](results/swage-nf4-s10-packed-1.json) took 27.18 seconds to reach ready, including kernel selection. Three automatic cache hits had a median of 9.06 seconds. The automatic selector chose native attention for these runs.

With cuDNN pinned, median setup across three 12-step trials went from 17.37 to 7.35 seconds. The first direct run also had a kernel cache miss. A [slow cache hit](results/swage-nf4-s10-cached3-1.json) included five steps with overlapping GPU activity. We kept it in the median. Disk caching stays opt-in.

To repeat the supervised comparison, use the [benchmark commands](native/LLM.md#native-4-bit-qlora) with `--steps 256 --batch 4 --length 48 --validation-size 256`. Build with `-Vendor` and set `--backend cudnn` for swage. Add `--nf4-cache cache/private` on a repeat run, then add `--graph`. The standard wheel has native attention only.

The scripts and tests are in [92fe160](https://github.com/codepawl/swage/tree/92fe160). For the [Qwen3 run](native/LLM.md#evaluate-held-out-prompts), use [the 1.7B base](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) with its tokenizer config and both original shards. Use the default attention setting for each engine.

## Qwen3 and 14B

The [Qwen3-1.7B check](results/swage-nf4-s14-parity.json) matched the Transformers tokenizer and top prediction on one Vietnamese prompt. Relative L2 error was 0.00000183 for pretrained FP32 logits and 0.00000067 for full gradients on a tiny two-layer configuration. The [Windows installation check](results/swage-nf4-s13-install.json) stopped after one accumulated update, resumed through step three and reloaded the exported adapter with identical validation loss.

The [held-out comparison](results/swage-nf4-s12-q3-summary.json) used 128 train, 32 validation and 32 separate test prompts. With `--steps 32 --validation-size 32 --test-size 32 --select-by macro_f1`, each engine selected step 32. Warm throughput divides 192 padded positions by the median update time after four warmup steps. Only four positions per update carried labels.

| Qwen3-1.7B | Warm positions/s | Peak GiB | Test macro-F1 |
| --- | ---: | ---: | ---: |
| [swage](results/swage-nf4-s12-q3-swage.json) | 1562.4 | 2.284 | 0.4451 |
| [PyTorch and PEFT](results/swage-nf4-s12-q3-torch.json) | 601.3 | 2.628 | 0.4851 |
| [Unsloth](results/swage-nf4-s12-q3-unsloth.json) | 1432.7 | 2.497 | 0.4851 |

swage ran faster in this short check and scored lower on test prompts. Only two test prompts were neutral. Repeat across seeds and a larger held-out split before drawing conclusions.

We checked the [VRAM planner](results/swage-nf4-s14-memory.json) against four earlier 7B trials at 2K, 4K and 8K. The estimate before adding a reserve fell 0.16 to 0.18 GiB below peak process memory. It budgets 512 MiB extra by default. Other applications, allocator rounding and kernel probes can change the peak.

### Fitting Qwen2.5-14B on 12 GB

[Qwen2.5-14B](https://huggingface.co/Qwen/Qwen2.5-14B/tree/97e1e76335b7017d8f67c08a19d103c0504298c9) completed 12 optimizer updates on an RTX 3060. We kept the BF16 input table in host memory and recomputed decoder blocks from BF16 checkpoints. The output head stayed on the GPU. With rank 4 and 128 positions, the adapters contained 3,145,728 trainable parameters.

The [direct run](results/swage-nf4-s14-14b-host.json) used 9.106 GiB of dedicated GPU memory against a 9.380 GiB budget. The host table and lookup buffer took 1.451 GiB. Peak process working set reached 5.590 GiB, including mapped files. Sampled WDDM shared memory peaked at 0.078 GiB.

Ready time included 6.19 seconds of source verification and 21.50 seconds of weight loading. The slowest update took 0.803 seconds. Warm throughput was 161.88 padded positions/s. With one sentiment digit per example, the 12 updates averaged 1.27 supervised tokens/s. Eight validation prompts are enough to exercise scoring. They cannot measure answer quality.

| NF4 trial | Ready (s) | Total (s) | Peak process RAM (GiB) | Warm positions/s | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Direct, auto](results/swage-nf4-s14-14b-host.json) | 31.72 | 48.51 | 5.590 | 161.88 | 3.13685 |
| [Cache creation, auto](results/swage-nf4-s14-14b-packed-1.json) | 44.16 | 61.55 | 10.373 | 166.35 | 3.14483 |
| [Cache reuse, auto](results/swage-nf4-s14-14b-packed-2.json) | 12.20 | 28.74 | 8.983 | 164.48 | 3.14483 |
| [Cache reuse, fixed](results/swage-nf4-s14-14b-fixed-cached.json) | 11.55 | 27.88 | 8.980 | 165.09 | 3.12753 |
| [Direct, fixed](results/swage-nf4-s14-14b-fixed-direct.json) | 18.35 | 35.17 | 5.586 | 164.00 | 3.12753 |

The cache took 7,431,782,480 bytes on disk. The first write increased setup time and peak process RAM. Reuse cut automatic setup from 31.72 to 12.20 seconds. All five runs used identical inputs and initial adapters.

Automatic selection chose cuDNN throughout, but the projection tuner selected different numbers of plans. The direct run differed from the cache creation run by up to 0.09172296524047852 in update loss. Cache creation and reuse produced identical update losses. With cuDNN pinned and projection tuning disabled, the direct and cached runs also matched at every update. These runs do not establish the cause of the automatic variation.

Use the vendor build with [the supervised runner](native/LLM.md#evaluate-held-out-prompts) at [92fe160](https://github.com/codepawl/swage/tree/92fe160). Pass `--engine swage --steps 12 --validation-size 8 --batch 1 --length 128 --host-embeddings --checkpoint-blocks --max-shared-mib 2048`. Add psutil to the benchmark environment to capture Windows working set. Repeat with the same `--nf4-cache` directory and fresh result filenames. For the fixed pair, add `--backend cudnn --no-tune`. All runs used eager execution.

## Long context on a 12 GB RTX 3060

We tested Qwen2.5-7B on Windows with NF4 weights, rank 4 Q and V adapters, BF16 compute, checkpointing and one sequence per step. Each row links to its raw file. The [comparison](results/swage-nf4-s9-summary.json) checks hashes for the local model, initial adapter and input batches. The control used [488e328](https://github.com/codepawl/swage/tree/488e328e55c705d272296af97cc09935b142dada).

Each completed run has seven updates on random tokens. Warm tokens per second use the median of steps 5 to 7. Update time includes all seven steps. Dedicated and shared memory are sampled process peaks in GiB. They can peak at different times.

These short runs measure capacity and timing. They cannot establish a speed ranking or predict answer quality.

| Length | Run | Warm tok/s | Update seconds | Dedicated / shared GiB |
| --- | --- | ---: | ---: | ---: |
| 4K | [swage control (cuDNN)](results/swage-nf4-s7-check-4096-r1-swage.json) | 485.33 | 58.20 | 7.831 / 0.078 |
| 4K | [swage with 256 MiB cap (cuDNN)](results/swage-nf4-s9-shared-4096.json) | 528.97 | 53.52 | 7.642 / 0.078 |
| 4K | [swage automatic budget (cuDNN)](results/swage-nf4-s9-auto-4096.json) | 504.91 | 57.54 | 7.642 / 0.078 |
| 4K | [Unsloth](results/swage-nf4-s7-check-4096-r1-unsloth.json) | 496.05 | 68.71 | 8.071 / 0.078 |
| 4K | [PyTorch](results/swage-nf4-s7-check-4096-r1-torch.json) | stopped | incomplete | 11.227 / 4.328 |
| 8K | [swage control (built-in)](results/swage-nf4-s7-check-8192-r1-swage.json) | 334.83 | 172.46 | 9.772 / 0.076 |
| 8K | [swage automatic budget (cuDNN)](results/swage-nf4-s9-shared-8192.json) | 501.56 | 115.71 | 9.405 / 0.078 |
| 8K | [swage with host embeddings (cuDNN)](results/swage-nf4-s9-host-8192.json) | 474.23 | 129.90 | 8.390 / 0.078 |
| 8K | [Unsloth](results/swage-nf4-s7-check-8192-r1-unsloth.json) | 458.53 | 139.48 | 9.364 / 0.078 |
| 8K | [PyTorch](results/swage-nf4-s7-check-8192-r1-torch.json) | stopped | incomplete | 10.737 / 13.703 |

At 4K, both optimized runs selected cuDNN. The automatic budget reduced update time by 1.13% against the original build. The 256 MiB run reduced it by 8.04%. Both saved 194 MiB. A single trial per setting cannot isolate the effect of the budget.

At 8K, swage used 42 MiB more dedicated memory than Unsloth with the embedding table on the GPU. The optional `--host-embeddings` mode moves that table to system memory. It needs about 1 GiB of host space for this model plus staging space. At 8K, that saved 1,040 MiB on the GPU and took 12.26% longer across seven updates. Different background loads can affect the gap.

We [stopped the PyTorch trials](results/swage-nf4-s7-check-stops.json) to keep the desktop responsive. At 4K, the first two updates took 119.349 and 208.214 seconds. At 8K, shared memory reached 13.70 GiB before the first update finished. Neither trial raised a confirmed CUDA allocation error. The [earlier completed 4K trial](results/swage-nf4-7b-4096-torch.json) remains separate from this comparison.

### Where the time went

The frozen MLP only needs the gate and up outputs to compute its gradients. At 4K, recomputing the down projection took [640.59 ms for the matrix product and 17.00 ms to expand weights](results/swage-nf4-s8-trace-4096.json). Both costs fell to [zero in the new trace](results/swage-nf4-s9-trace-4096.json). Forward and backward still run the projection. We excluded profiled runs from the table.

At 8K, the selector measured 298.72 ms for the built-in attention probe, 100.80 ms for cuDNN and 379.31 ms for CUTLASS. Both vendor kernels passed the sampled numerical checks. Seven full updates took 56.75 fewer seconds with the new configuration.

The output layer now reuses the NF4 expansion buffer for scores and gradients when both fit. At 8K, the old 256 MiB workspace limit excluded cuDNN, which requested 337 MiB. The automatic limit permits 592 MiB by reusing the existing MLP buffer. Probing can consume additional temporary memory. The biggest absolute loss differences against the controls were 0.000835 at 4K and 0.003433 at 8K. The 8K pair includes a change of attention backend.

### Investigating the 31 second step

Step 10 of [the second 2K run](results/swage-nf4-s7-long-2048-r2-swage.json) took 31.015 seconds, 7.11 times its warm median. In its [estimated time window](results/swage-nf4-s9-stalls-2048.json), all 28 samples showed 100% GPU activity, 1,905 MHz and 75 C. Median memory activity was 11%. Shared usage peaked at 80 MiB for the run. The original log did not separate processes.

In a [new 2K control](results/swage-nf4-s9-release-2048.json), step 5 took 17.08 seconds. Median activity on the busiest worker engine was 24%, while another process reached a median of 69%. At step 8 those readings were 80% and 13%, and the step took 5.04 seconds. GPU sharing can explain a similar slowdown. The old samples cannot identify the original cause.

The [34-step repeat](results/swage-nf4-s9-long-2048.json) used the original random batches. Step 10 took 3.78 seconds, the warm median was 3.83 seconds and the longest step took 4.03 seconds. The updates took 130.17 seconds in total. The three earlier runs took 141.98, 216.89 and 154.13 seconds. No new step crossed the overlap threshold. Desktop load varied between runs, so the difference includes more than the change to the decoder.

### Isolating the 2K changes

Each of these runs used 12 updates with cuDNN. The original build had concurrent GPU activity in seven steps. We repeated the control and kept both measurements. The host option moves the input embedding table to system RAM.

| Length | Run | Warm tok/s | Update seconds | Dedicated / shared GiB |
| --- | --- | ---: | ---: | ---: |
| 2K | [Original control (cuDNN)](results/swage-nf4-s9-release-2048.json) | 231.83 | 114.66 | 6.944 / 0.076 |
| 2K | [Repeated control (cuDNN)](results/swage-nf4-s9-repeat-2048.json) | 474.15 | 51.50 | 6.944 / 0.076 |
| 2K | [Shorter replay (cuDNN)](results/swage-nf4-s9-replay-2048.json) | 536.57 | 45.60 | 6.944 / 0.076 |
| 2K | [Shorter replay and shared buffers (cuDNN)](results/swage-nf4-s9-shared-2048.json) | 527.87 | 47.61 | 6.741 / 0.076 |
| 2K | [Shared buffers and host embeddings (cuDNN)](results/swage-nf4-s9-host-2048.json) | 552.94 | 44.84 | 5.726 / 0.076 |

In the repeated control, activity on the busiest other engine had a median of 1% during updates. Both decoder changes together reduced total update time by 7.56% against this control. Compared with shorter replay alone, sharing buffers reduced the peak by 208 MiB. Total update time rose from 45.60 to 47.61 seconds for that pair, a 4.4% increase. The longer run above used both changes. We need more matched trials to isolate the timing cost of reusing memory.

[Reproduction and diagnostics](native/LLM.md#repeat-the-three-engine-comparison) cover one-round screens, configurable shared memory limits and the per-step activity report.

## Repeated QLoRA trials and fused NF4 products

We revisited [the original 7B runs](#native-4-bit-qlora) on the same Windows RTX 3060. [Swage 3d1b5ea](https://github.com/codepawl/swage/tree/3d1b5ea46e1f41b7d725a8f9f0c8cdf8d96a35e6) contains the final kernel, checks and commands for this series.

The [rotating benchmark](native/LLM.md#repeat-the-three-engine-comparison) starts each engine in a fresh process. Each engine runs first, second and third once. It hashes the actual local checkpoint, config and tokenizer before the worker starts. This reads the shards and can warm the file cache. The raw files record hashing time separately.

For each worker we sampled dedicated and shared GPU memory by process. Device-wide samples cover utilization, clocks, power and temperature. Other applications can affect those samples. A native build used the CPU during some short measurements. The runner recorded the starting load, without attempting to subtract background work.

### Short feedback batches

Each run processed 34 batches of four UIT-VSFC prompts. Each prompt has 48 padded positions and one supervised token. Warm speed divides 192 positions by the median step time after four warmup updates. The labelled rate counts all 136 targets over all update time. It equals examples per second for this task. Eight validation prompts only check that scoring works.

| Engine | Warm tok/s R1 | R2 | R3 | Median | Median absolute deviation | Labelled tok/s | Dedicated / shared GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swage | [460.52](results/swage-nf4-s7-48-r1-swage.json) | [459.33](results/swage-nf4-s7-48-r2-swage.json) | [439.71](results/swage-nf4-s7-48-r3-swage.json) | 459.33 | 1.19 | 9.46 | 6.974 / 0.076 |
| PyTorch | [379.94](results/swage-nf4-s7-48-r1-torch.json) | [442.86](results/swage-nf4-s7-48-r2-torch.json) | [425.57](results/swage-nf4-s7-48-r3-torch.json) | 425.57 | 17.29 | 8.77 | 7.333 / 0.078 |
| Unsloth | [495.78](results/swage-nf4-s7-48-r1-unsloth.json) | [462.12](results/swage-nf4-s7-48-r2-unsloth.json) | [480.62](results/swage-nf4-s7-48-r3-unsloth.json) | 480.62 | 15.16 | 7.39 | 6.864 / 0.078 |

Unsloth led after warmup in all three rounds. Swage had the highest labelled rate over all 34 updates. Unsloth's first step took between 3.31 and 4.58 seconds. Swage's first step took between 0.40 and 0.45 seconds.

The final two columns report medians across rounds. See [all trials and dispersion](results/swage-nf4-s7-48-summary.json) for the timing breakdown. These short runs do not supersede the [1,024-step quality and speed results](#after-1024-updates).

### 2K throughput over 34 updates

We repeated the 2K comparison on Qwen2.5-7B with 30 timed updates after four warmup steps. Each engine ran in every slot across three rounds. Each run used the same 69,583 random next-token targets, batch size one, block checkpointing and 256-position output tiles. These runs measure performance and memory. They cannot measure model quality.

The [nine-run report](results/swage-nf4-s7-long-2048-summary.json) checks the local model, adapter and batch hashes. Warm throughput divides 2,048 positions by the median step time after warmup. The last column gives median peak memory for the worker process.

| Engine | Warm tok/s R1 | R2 | R3 | Median | Median absolute deviation | Dedicated / shared GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| swage | [496.65](results/swage-nf4-s7-long-2048-r1-swage.json) | [469.77](results/swage-nf4-s7-long-2048-r2-swage.json) | [459.82](results/swage-nf4-s7-long-2048-r3-swage.json) | 469.77 | 9.95 | 6.958 / 0.078 |
| PyTorch | [333.75](results/swage-nf4-s7-long-2048-r1-torch.json) | [329.69](results/swage-nf4-s7-long-2048-r2-torch.json) | [344.26](results/swage-nf4-s7-long-2048-r3-torch.json) | 333.75 | 4.06 | 8.622 / 0.078 |
| Unsloth | [497.66](results/swage-nf4-s7-long-2048-r1-unsloth.json) | [505.92](results/swage-nf4-s7-long-2048-r2-unsloth.json) | [490.53](results/swage-nf4-s7-long-2048-r3-unsloth.json) | 497.66 | 7.13 | 7.263 / 0.078 |

The second table includes all 34 optimizer updates. First step, labelled rate and worker time are medians across rounds. The pooled rate divides all 208,749 targets by the combined update time across three runs. Worker time includes initialization and excludes hashing the model files.

| Engine | Update time R1, s | R2, s | R3, s | First step, s | Labelled tok/s | Worker time, s | Pooled labelled tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| swage | 141.98 | 216.89 | 154.13 | 4.54 | 451.46 | 170.54 | 406.92 |
| PyTorch | 210.13 | 217.16 | 203.85 | 6.46 | 331.14 | 240.40 | 330.75 |
| Unsloth | 162.05 | 162.38 | 153.84 | 18.73 | 429.39 | 199.00 | 436.47 |

Unsloth led swage after warmup in all three rounds. The default swage build used cuDNN and kept the embeddings on the GPU. Its dedicated peak was 312 MiB lower than Unsloth's. Unsloth patched QKV in all 28 layers. Its Windows build used PyTorch attention because xFormers could not load.

In the second swage run, step 10 took 31.02 seconds. The median after warmup was 4.36 seconds per step. The process peaked at 80 MiB of shared GPU memory in each round. The logs do not isolate the cause of the slowdown. We retained every step.

This matters when reading the rates. The median swage run processed more labelled tokens per second than the median Unsloth run. Across all 102 updates per engine, Unsloth processed 436.47 labelled tokens per second and swage processed 406.92.

To reproduce this comparison, use the [rotating benchmark](native/LLM.md#repeat-the-three-engine-comparison) with `-Length 2048 -Steps 34` and a new output directory. The [benchmark source](https://github.com/codepawl/swage/tree/a27e8e2fa20e90028e811168b70afc4d132ebb7f/native) stayed fixed throughout the sweep.

### Rotated 2K capacity check

The [nine measurements](results/swage-nf4-s7-2048-summary.json) used batch one, random next-token labels, checkpointing and 256-position output tiles. We retained seven completed files after an interruption and finished the two missing slots. Each run has only three steps after warmup. The reporter withholds a speed ranking even though the order repeated.

| Engine | Warm tok/s R1 | R2 | R3 | Median | Median absolute deviation | Dedicated / shared GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Swage | [507.43](results/swage-nf4-s7-2048-r1-swage.json) | [502.76](results/swage-nf4-s7-2048-r2-swage.json) | [510.62](results/swage-nf4-s7-2048-r3-swage.json) | 507.43 | 3.19 | 6.958 / 0.078 |
| PyTorch | [351.40](results/swage-nf4-s7-2048-r1-torch.json) | [346.11](results/swage-nf4-s7-2048-r2-torch.json) | [355.78](results/swage-nf4-s7-2048-r3-torch.json) | 351.40 | 4.37 | 8.622 / 0.078 |
| Unsloth | [510.27](results/swage-nf4-s7-2048-r1-unsloth.json) | [505.43](results/swage-nf4-s7-2048-r2-unsloth.json) | [516.99](results/swage-nf4-s7-2048-r3-unsloth.json) | 510.27 | 4.84 | 7.263 / 0.078 |

Swage selected cuDNN in all three 2K runs and its own attention in the three short runs. The median 2K speed gap between Swage and Unsloth was smaller than either engine's median absolute deviation.

### Where the 7B decoder spends time

We used CUDA events on the fifth eager update. Each projection records weight expansion and matrix multiplication separately. The gate and up columns combine those costs for the paired MLP projection across all 28 layers. Total expansion covers all NF4 projections. It overlaps the gate and up columns. Instrumented runs are excluded from speed rankings.

| Length | Step ms | All NF4 expansion ms | Share | Gate and up forward ms | Recompute ms | Backward ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [48, batch four](results/swage-nf4-s8-trace-48.json) | 417.59 | 109.36 | 26.19% | 110.24 | 0 | 108.41 |
| [2,048](results/swage-nf4-s8-trace-2048.json) | 4,142.03 | 168.46 | 4.07% | 707.86 | 629.36 | 621.90 |
| [4,096](results/swage-nf4-s8-trace-4096.json) | 8,715.28 | 171.81 | 1.97% | 1,279.20 | 1,348.52 | 1,304.95 |

At 4K, removing all NF4 expansion time alone could save less than 2% of the measured step. For the short run, the paired projection spent 63.11 ms on expansion. We tested [decoding inside a tensor core kernel](native/nf4_gemm.cuh) on this shape first.

### Gate and up kernel experiment

The [first numerical test](results/swage-nf4-s8-parity.json) compared a 64-row kernel with the existing cuBLAS path. The [expanded test](results/swage-nf4-s8-wide-parity.json) also covered 192 rows. Each small decoder ran eight updates with block checkpointing on and off. Both variants passed the forward, input gradient, adapter gradient, logits, AdamW state, adapter and loss checks. The largest absolute loss gap was below 0.000089.

We then fixed the native attention backend and disabled projection tuning for the 7B trials. All used identical initial adapters and 34 batches of four feedback prompts. The 64-row kernel decodes each weight tile three times across a batch. The 192-row version shares one decode across all positions.

The first pair ran before the 2K sweep. We then tested both tile sizes before repeating the cuBLAS control. Two more rounds compared only 192 rows and cuBLAS in opposite orders. These tests used eight validation prompts for execution checks only.

| Kernel in run order | 34 updates, s | Warm tok/s | Labelled tok/s | Dedicated GiB |
| --- | ---: | ---: | ---: | ---: |
| [cuBLAS](results/swage-nf4-s8-stage.json) | 14.444 | 456.65 | 9.42 | 6.858 |
| [64 rows](results/swage-nf4-s8-wmma.json) | 15.189 | 431.66 | 8.95 | 6.727 |
| [192 rows](results/swage-nf4-s8-wide.json) | 13.373 | 487.07 | 10.17 | 6.727 |
| [64 rows](results/swage-nf4-s8-wmma2.json) | 14.517 | 449.55 | 9.37 | 6.727 |
| [cuBLAS](results/swage-nf4-s8-stage2.json) | 14.437 | 457.18 | 9.42 | 6.858 |
| [cuBLAS](results/swage-nf4-s8-stage3.json) | 14.350 | 460.97 | 9.48 | 6.858 |
| [192 rows](results/swage-nf4-s8-wide2.json) | 12.911 | 509.42 | 10.53 | 6.727 |
| [192 rows](results/swage-nf4-s8-wide3.json) | 12.871 | 508.35 | 10.57 | 6.727 |
| [cuBLAS](results/swage-nf4-s8-stage4.json) | 14.424 | 452.31 | 9.43 | 6.858 |

The 64-row kernel lost both comparisons. For 192 rows we used the last three cuBLAS controls in chronological order. The 34 updates took 7.37%, 10.03% and 10.77% less time.

Weight scratch fell from 271,581,184 to 135,790,592 bytes. Peak dedicated memory fell by 134 MiB. Each process used 76 MiB of shared GPU memory at peak.

These savings cover whole optimizer steps, excluding startup and evaluation. Worker time including setup rose in the first comparison from 28.62 to 29.93 seconds. Startup varied substantially, with 25.11 seconds to reach training for the final control. The largest absolute training loss difference between the staged and fused 7B runs was 0.0381770133972168. The small decoder tolerance above does not establish equivalence on 7B.

### Gate validation after 256 updates

We trained on 1,024 distinct sentiment prompts and scored 256 disjoint validation prompts before training, halfway through and at the end. We ran the fused kernel first. We kept the 48-position prompts, batch of four, native attention and untuned projections. The [pair comparison](native/LLM.md#inspect-nf4-projection-costs) checks workload hashes and recomputes scores from the confusion matrices.

| Kernel | Updates, s | Worker, s | Warm tok/s | Dedicated GiB | Macro F1 at 128 | Macro F1 at 256 | Final loss | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [192 rows](results/swage-nf4-s8-wide256.json) | 100.257 | 150.154 | 499.92 | 6.727 | 0.614071 | 0.622148 | 0.297347 | 234/256 |
| [cuBLAS](results/swage-nf4-s8-stage256.json) | 111.719 | 163.852 | 449.70 | 6.858 | 0.616211 | 0.622148 | 0.297195 | 234/256 |

The fused path saved 10.26% of update time in this pair. Both processes peaked at 76 MiB of shared memory. The largest absolute training loss gap was 0.05919524468481541. The fused run had slightly higher final validation loss. The final confusion matrices matched, including zero correct predictions for the ten neutral examples.

Based on the [matched pairs](results/swage-nf4-s8-gate-decision.json), we keep cuBLAS as the default. The 192-row kernel remains an explicit experiment. This single seed and short classification task cannot establish quality on longer runs or other tasks. Repeat across seeds and verify exported adapters before considering automatic selection. Both vendor builds passed 33 tests without PyTorch, including checkpoint resume and benchmark checks.

## Native 4-bit QLoRA

On one 12 GB RTX 3060, Swage trained [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796) without PyTorch. It finished 1,024 updates with a sampled peak of 6.972 GiB. PyTorch used 7.333 GiB and Unsloth used 6.864 GiB. Swage had the lowest final validation loss and the slowest average update rate.

[Train an adapter](native/LLM.md#native-4-bit-qlora) | [Run the comparison](native/LLM.md#compare-nf4-engines) | [Validate saved results](native/report_nf4.py)

### What we compared

Each engine quantized the same 196 frozen projections to NF4 with one FP32 scale per 64 values and no nested quantization. Embeddings and the output head stayed on the GPU in BF16. All three trained 1,261,568 FP32 adapter parameters on Q and V. We set rank and alpha to four and disabled dropout. AdamW used a learning rate of 0.0001 and weight decay of 0.01. The [reporter](native/report_nf4.py) checks the SHA-256 digests of initial adapter weights and all input and label batches, including validation.

* Swage packed the weights during loading. The [native CUDA kernels](native/nf4.cuh) expand each active projection into reusable BF16 storage for cuBLAS. Gate and up share one expansion and GEMM. A [synthetic check](results/swage-nf4-parity.json) matched bitsandbytes on all 3,014,656 reconstructed BF16 values from seven projections.
* PyTorch 2.11.0+cu128 used Transformers 5.18.0, PEFT 0.22.0, [bitsandbytes](https://huggingface.co/docs/bitsandbytes/en/reference/nn/linear4bit) 0.51.0 and SDPA. We used fused AdamW.
* [Unsloth](https://github.com/unslothai/unsloth) 2026.12.11 applied its QKV patches to 28 layers and compiled each Qwen2 block as a region. It used PyTorch attention because xFormers failed to load and FlashAttention 2 was unavailable. A [3B compatibility check](results/swage-nf4-unsloth-check.json) used just eight validation prompts.

The [benchmark](native/compare_nf4.py) calls the decoder, output head, full-vocabulary loss, backward and optimizer directly. The Python controls share an outer update loop. No worker uses explicit CUDA Graph capture for the matched comparisons.

We launched each engine in a separate process. Windows per-process counters sampled dedicated GPU memory about every 100 ms. They can miss brief peaks. The raw files also record device-wide deltas, which include other desktop applications.

### After 1,024 updates

The [UIT-VSFC](https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/tree/c572aed01a811a1dbc68e9aed9f9e684980a10a2) workload used 4,096 distinct Vietnamese training prompts, four per batch. Of the 48 padded positions per prompt, one predicted the sentiment digit. We disabled block checkpointing. Validation covered the same 256 held-out prompts five times. Classification compares the three digit logits.

Mean speed counts all 196,608 padded training positions over all updates. Warm speed uses the median step time after four updates. Ready covers launch through model preparation. Wall time includes startup, validation and shutdown. Each engine ran once on a shared desktop with fluctuating load. The ranking can change on an idle GPU.

| Engine and raw data | Ready s | Updates s | Wall s | Mean tok/s | Warm tok/s | Examples/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Swage](results/swage-nf4-7b-swage.json) | 49.40 | 735.47 | 868.70 | 267.32 | 389.60 | 5.57 | 6.972 |
| [PyTorch](results/swage-nf4-7b-torch.json) | 29.03 | 542.40 | 651.80 | 362.48 | 426.54 | 7.55 | 7.333 |
| [Unsloth](results/swage-nf4-7b-unsloth.json) | 67.13 | 660.25 | 879.18 | 297.78 | 425.74 | 6.20 | 6.864 |

PyTorch finished first. Swage spent 43.61 seconds loading and quantizing weights. Unsloth spent 19.62 seconds in its first training update. Including validation and startup, Swage finished 10.48 seconds before Unsloth.

| Engine | Macro F1 at 0 | 256 | 512 | 768 | 1,024 | Final correct | Final accuracy | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Swage | 0.26970 | 0.62215 | 0.68558 | 0.73292 | 0.68776 | 238 | 92.97% | 0.23913 |
| PyTorch | 0.26920 | 0.62453 | 0.68531 | 0.79560 | 0.63105 | 237 | 92.58% | 0.24283 |
| Unsloth | 0.25940 | 0.62723 | 0.68531 | 0.73292 | 0.68776 | 238 | 92.97% | 0.24301 |

All three reached their highest sampled macro F1 at step 768. PyTorch classified four of ten neutral examples correctly there. Swage and Unsloth each classified two correctly. At step 1,024 Swage and Unsloth had identical confusion matrices with only one correct neutral prediction. PyTorch missed all ten. One neutral prediction accounts for the entire gap in final accuracy.

The small validation set, single seed, differing initial logits and one-token sentiment task limit what this says about model quality. The results do not establish an advantage on chat, reasoning or long-context convergence.

### Longer sequences on the same 7B model

Each worker trained seven steps on random next-token inputs at batch one, using block checkpointing and a 256-position tiled output head. Swage used BF16 residual checkpoints. Warm speed uses the last three steps. These short runs measure capacity and speed. Only the sentiment runs above measure held-out quality.

| Length | Engine and raw data | Mean tok/s | Warm tok/s | Peak GiB | Updates s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | [Swage, first session](results/swage-nf4-7b-2048-swage.json) | 257.05 | 265.89 | 6.958 | 55.77 |
| 2,048 | [Swage, repeat](results/swage-nf4-7b-2048-swage-repeat.json) | 515.28 | 523.91 | 6.958 | 27.82 |
| 2,048 | [PyTorch](results/swage-nf4-7b-2048-torch.json) | 343.04 | 349.90 | 8.622 | 41.79 |
| 2,048 | [Unsloth](results/swage-nf4-7b-2048-unsloth.json) | 268.90 | 531.21 | 7.263 | 53.31 |
| 4,096 | [Swage](results/swage-nf4-7b-4096-swage.json) | 501.20 | 502.03 | 7.831 | 57.21 |
| 4,096 | [PyTorch](results/swage-nf4-7b-4096-torch.json) | 129.88 | 138.31 | 11.722 | 220.75 |
| 4,096 | [Unsloth](results/swage-nf4-7b-4096-unsloth.json) | 434.37 | 512.86 | 8.071 | 66.01 |
| 8,192 | [Swage only](results/swage-nf4-7b-8192-swage.json) | 353.19 | 354.13 | 9.772 | 162.36 |

The first 2K Swage run used the busier desktop session from the 1,024-step experiments. We repeated it in the next session immediately after PyTorch. Both measurements used identical input and adapter hashes. Peak memory stayed constant while update time nearly halved. Unsloth's first 2K step took 30.20 seconds, which explains the difference between its mean and warm speeds.

PyTorch completed 4K under memory pressure. A [separate Windows sample](results/swage-nf4-7b-4096-torch-memory.json) recorded 11.32 GiB of dedicated and 3.68 GiB of shared GPU memory in that worker at the same instant. Its speed here can differ substantially on a larger GPU.

At 8K, Swage completed all seven steps using native attention with both the embeddings and activation checkpoints on the GPU. We ran only Swage at this length. This result establishes feasibility on the test card.

### Timing repeats and memory changes

We repeated the first 32 training batches on the quieter desktop with eight validation prompts. Swage selected cuDNN in this run and its built-in attention in the long run. Changes in load and kernel selection prevent us from attributing the timing difference to a single cause.

| Engine | Mean tok/s | Warm tok/s | Peak GiB |
| --- | ---: | ---: | ---: |
| [Swage](results/swage-nf4-7b-short-swage.json) | 472.17 | 471.81 | 6.976 |
| [PyTorch](results/swage-nf4-7b-short-torch.json) | 442.32 | 442.43 | 7.333 |
| [Unsloth](results/swage-nf4-7b-short-unsloth.json) | 422.20 | 475.11 | 6.864 |

The eight-step trials below compare Swage configurations. In automatic mode the [older build](results/swage-nf4-7b-before.json) selected native attention. The [compact output gradient](results/swage-nf4-7b-head.json), [host input embeddings](results/swage-nf4-7b-host.json) and [graph replay](results/swage-nf4-7b-graph.json) runs selected cuDNN. To isolate the changes we also ran with `--backend native --no-tune`. Each row below uses the same batches.

| Change | Warm tok/s | Peak GiB | Eight updates s |
| --- | ---: | ---: | ---: |
| [Separate gradient cast, earlier build](results/swage-nf4-7b-fixed-before.json) | 460.72 | 6.968 | 3.336 |
| [BF16 gradient from cross entropy](results/swage-nf4-7b-fixed-head.json) | 453.38 | 6.858 | 3.379 |
| [BF16 gradient and host embeddings](results/swage-nf4-7b-fixed-host.json) | 466.34 | 5.843 | 3.292 |
| [BF16 gradient and graph replay](results/swage-nf4-7b-fixed-graph.json) | 470.09 | 6.905 | 3.303 |

All four fixed configurations produced the same eight training losses. The fused gradient reduced the sampled peak by 112 MiB but took slightly longer. Holding the input table in host memory reduced peak VRAM by another 1.016 GiB. It used 1,091,371,008 bytes of host storage for weights and staging. These single short runs cannot establish a consistent speed gain.

We also instrumented one eager update with CUDA events. [The first trace](results/swage-nf4-7b-trace.json) took 2,154 ms under desktop load. In [the quieter repeat](results/swage-nf4-7b-trace-repeat.json), BF16 matrix products took 278.12 ms and NF4 expansion took 121.59 ms out of 439.37 ms. Attention took 6.54 ms. For this short sequence the next optimization candidate is decoding packed weights inside the matrix multiplication kernel. Both traces include profiling overhead.

### Save, resume and reload

We used the [CLI example](native/LLM.md#native-4-bit-qlora) on 12 uppercase prompts and four validation prompts. [The two-epoch test](results/swage-nf4-7b-export.json) restored weights, AdamW moments and the step counter. Resuming at step six reproduced validation loss 0.128151763266942 and reused six projection choices. The final training-time validation loss was 0.0496733.

The exported adapter contained 5,060,984 bytes of weights and metadata in a safetensors file. Fresh native evaluation gave 0.0495137. Transformers, PEFT and bitsandbytes gave 0.0521179 on the same 12 target tokens. The absolute difference was 0.0026041. This checks interoperability on a tiny task.

## Startup and validation

We measured BF16 Q and V LoRA on Qwen2.5-3B (Base) and Qwen2.5-Coder-3B (Coder). Both checkpoints share an architecture. We used rank four, AdamW at 0.0001, block checkpointing and CUDA Graphs. Swage used BF16 residuals. PyTorch 2.11 used Transformers, PEFT, SDPA and fused AdamW. The two measurements below use different workloads.

### From process launch to the first update

Each fresh worker trained seven steps with batch one at 2,048 tokens. All workers saw the same seeded random tokens. Ready measures worker launch through imports, loading and selection. First update also includes one synchronized optimizer step.

Wall time includes all seven steps and shutdown. Warm throughput uses the median of the last three steps. Peak is dedicated GPU memory sampled by process about every 100 ms.

| Model | Engine | Ready s | First update s | Warm tok/s | Peak GiB | Wall s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Base before](results/swage-sdpa-start-before-2048.json) | Swage profile | 26.388 | 28.986 | 896.59 | 6.739 | 43.06 |
| [Base before](results/swage-sdpa-start-before-2048.json) | PyTorch | 21.072 | 25.109 | 775.75 | 7.972 | 44.45 |
| [Base](results/swage-start-final-base3-2048.json) | PyTorch | 16.494 | 22.454 | 440.08 | 7.972 | 50.10 |
| [Base](results/swage-start-final-base3-2048.json) | Swage profile | 5.961 | 8.054 | 1065.21 | 6.739 | 19.84 |
| [Base](results/swage-start-final-base3-2048.json) | Swage reuse | 5.069 | 7.161 | 304.14 | 6.726 | 31.91 |
| [Base repeat](results/swage-start-repeat-base3-2048.json) | Swage reuse | 7.837 | 12.570 | 806.08 | 6.726 | 29.46 |
| [Base repeat](results/swage-start-repeat-base3-2048.json) | PyTorch | 15.076 | 21.147 | 772.57 | 7.972 | 42.75 |
| [Coder](results/swage-start-final-code3-2048.json) | Swage profile | 6.741 | 9.501 | 285.41 | 6.739 | 38.77 |
| [Coder](results/swage-start-final-code3-2048.json) | Swage reuse | 5.738 | 10.367 | 504.15 | 6.726 | 38.27 |
| [Coder](results/swage-start-final-code3-2048.json) | PyTorch | 18.053 | 26.367 | 765.57 | 7.972 | 51.07 |

On Base, the time to first update dropped from 28.99 seconds before the changes to 8.05 seconds after them with fresh profiling. Weight mapping and GPU checks reduced the measured loading phase from 23.70 to 4.19 seconds. The old and new controls ran at different times on a shared desktop, so these numbers include file cache and load effects.

The two profilers together took 1.03 seconds on Base and 1.20 seconds on Coder. Reusing six projection decisions and the cuDNN selection cut those times to 0.24 and 0.28 seconds respectively. Both workers were ready earlier. Coder took longer to finish the first update on reuse because that step slowed down.

PyTorch led warm throughput on both Coder trials and on the first cached Base trial. A repeat using the same Base cache measured 806.08 tokens/s versus 304.14 on the previous run. The same six hints were reused. The largest absolute loss difference between fresh and reused plans was below 0.0013. Desktop activity and step times varied substantially, so the speed difference cannot be attributed to caching alone.

### Native startup breakdown

Load includes Python wrapper overhead and weight loading. Setup covers GPU initialization, attention selection and allocation. SDPA is part of setup. GEMM is the projection tuner. Capture runs on the second native update, outside first-update time. The original decoder at `d84a853` only had external timing for setup and loading.

| Model | Mode | Load s | Setup s | SDPA s | GEMM s | Capture s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base before | Swage profile | 23.701 | 1.244 | n/a | 0.9172 | n/a |
| Base | Swage profile | 4.193 | 0.749 | 0.3615 | 0.6724 | 0.0315 |
| Base | Swage reuse | 4.167 | 0.510 | 0.1674 | 0.0744 | 0.0486 |
| Base repeat | Swage reuse | 6.443 | 0.639 | 0.1814 | 0.1286 | 0.0640 |
| Coder | Swage profile | 4.825 | 0.806 | 0.3805 | 0.8173 | 0.0624 |
| Coder | Swage reuse | 4.705 | 0.589 | 0.1972 | 0.0801 | 0.0397 |

Each model started with its own empty tuning directory. Reuse started a new process with the same directory. A cache miss here says nothing about the state of the OS file cache. The training CLI also fingerprints the dataset and checkpoint for restart integrity. This benchmark calls the decoder directly and excludes those CLI checks. [Reproduction commands](native/LLM.md#reproduce-startup-and-validation-runs) include all flags.

### Validation after 256 updates

We used 1,024 unique Vietnamese feedback prompts in 256 batches of four. We padded each prompt to 48 positions and supervised one sentiment digit per example. The same 256 disjoint validation prompts were scored before training, halfway through and at the end. The [reader](native/quality.py) verifies CSV hashes and filters duplicate token sequences after truncation. All four workers recorded the same batch digest.

Loss uses the full vocabulary. Accuracy and macro F1 use the highest logit among the three label digits. Examples per second counts the 1,024 examples divided by total update time, including capture and warmup. Wall time also includes all validation passes. These runs profiled without a saved kernel cache.

| Model | Engine | Examples/s | Peak GiB | Wall s | Loss 0 | Loss 128 | Loss 256 | Accuracy | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Base](results/swage-start-quality-base3-torch.json) | PyTorch | 15.29 | 7.077 | 120.25 | 3.84133 | 0.39693 | 0.35961 | 88.28% | 0.60003 |
| [Base](results/swage-start-quality-base3-compact.json) | Swage | 18.70 | 6.325 | 84.17 | 3.75355 | 0.40549 | 0.35977 | 88.67% | 0.60275 |
| [Coder](results/swage-start-quality-code3-torch.json) | PyTorch | 11.40 | 7.077 | 143.72 | 4.58685 | 0.41912 | 0.37569 | 89.06% | 0.60568 |
| [Coder](results/swage-start-quality-code3-compact.json) | Swage | 17.84 | 6.325 | 80.99 | 4.49569 | 0.42441 | 0.37635 | 88.67% | 0.60296 |

Swage classified one more example correctly on Base and one fewer on Coder. PyTorch had slightly lower final validation loss on both models. All four runs missed all ten neutral examples at step 256. The JSON includes per-class F1 and confusion matrices at each checkpoint. Rows are true labels and columns are predictions in negative, neutral, positive order.

This single-seed experiment measures short-prompt sentiment classification. It cannot establish generation quality, coding ability or convergence on long sequences. Swage and PyTorch ran sequentially on a shared desktop, so external load can change their relative speeds. No raw prompts or model weights are included.

Dataset credit goes to Nguyen et al., [UIT-VSFC](https://doi.org/10.1109/KSE.2018.8573337), KSE 2018. We used the pinned [CSV mirror](https://huggingface.co/datasets/ura-hcmut/UIT-VSFC/tree/c572aed01a811a1dbc68e9aed9f9e684980a10a2).

## Activation memory

These runs repeat the [attention study](#automatic-attention) on SmolLM2-1.7B with batch size one and rank-four Q and V adapters. Both engines used BF16 matrix products, checkpointed blocks, sliced loss and CUDA Graphs. Each engine trained for seven updates on the same seeded random tokens at each length. Warm throughput divides the input length by the median time of the last three steps. Wall time covers worker startup through shutdown, including selection, loading, tuning and graph capture.

[Storage options](native/LLM.md#reduce-activation-memory) affect block residuals. FP32 GPU is the Swage default. BF16 GPU rounds the output of each block on device. FP32 host preserves precision and pins 736 MiB of CPU memory at 4K or 1,472 MiB at 8K. PyTorch keeps its checkpoints on the GPU. Only the GPU rows compare modes without host transfers.

Process GiB is the peak dedicated GPU memory sampled for each worker PID through the Windows [performance counters](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw) about every 100 ms. NVML delta is the peak increase across the whole GPU sampled about every 10 ms. Other applications can increase or decrease this delta. Both methods can miss brief peaks. The rows follow execution order within each length.

| Run | Engine and residual storage | Warm tok/s | Process GiB | NVML delta GiB | Wall s | Max loss gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [4K](results/swage-sdpa-act-fused-4096.json) | PyTorch | 461.43 | 4.700 | 5.537 | 55.30 | ref |
| [4K](results/swage-sdpa-act-fused-4096.json) | Swage BF16 GPU | 564.52 | 4.356 | 5.471 | 47.55 | 0.015286 |
| [4K](results/swage-sdpa-act-fused-4096.json) | Swage FP32 host | 859.05 | 4.045 | 3.653 | 57.00 | 0.016615 |
| [4K](results/swage-sdpa-act-fused-4096.json) | Swage FP32 GPU | 1373.37 | 4.731 | 5.300 | 64.58 | 0.016345 |
| [4K repeat](results/swage-sdpa-act-reverse-4096.json) | Swage BF16 GPU | 550.11 | 4.356 | 5.087 | 46.48 | 0.016296 |
| [4K repeat](results/swage-sdpa-act-reverse-4096.json) | PyTorch | 373.24 | 4.700 | 5.540 | 73.67 | ref |
| [8K](results/swage-sdpa-act-fused-8192.json) | Swage BF16 GPU | 1517.31 | 5.259 | 5.902 | 75.31 | 0.035906 |
| [8K](results/swage-sdpa-act-fused-8192.json) | PyTorch | 829.44 | 5.907 | 6.510 | 76.57 | ref |
| [8K](results/swage-sdpa-act-fused-8192.json) | Swage FP32 host | 1361.46 | 4.637 | 4.800 | 56.03 | 0.032825 |

At 8K, BF16 GPU used 10.97% less dedicated memory than PyTorch. Warm throughput was 1.83 times that of PyTorch, while total time for the seven updates including setup differed by only 1.26 seconds. FP32 host had the smallest dedicated peak. It traded transfer time and pinned memory for more VRAM headroom. All Swage trials here selected cuDNN.

At 4K, the first PyTorch and BF16 GPU runs slowed sharply in the last two steps. The default FP32 GPU mode still used about 32 MiB more than PyTorch and had the longest wall time. Both final 4K orders measured 4.356 GiB for BF16 GPU and 4.700 GiB for PyTorch. Swage led warm throughput in both orders, but the size of the lead varied with desktop load.

The absolute loss gap stayed below 0.036 on the 1.7B comparisons. A separate [12-update text check](results/swage-sdpa-act-demo.json) used SmolLM2-135M at length 512 with BF16 residuals. Validation loss fell from 4.0093 to 3.8822. PEFT reloaded the adapter at 3.9659, a gap of 0.0837 against the 0.1 tolerance. With just 13 supervised validation tokens this checks export compatibility. It does not establish comparable downstream quality.

### Where the memory went

These are capacities in MiB for selected decoder buffers. The totals exclude frozen weights, optimizer state, CUDA driver and library overhead. Comparing them with the [previous allocation snapshot](results/swage-sdpa-act-before.json) isolates storage changes from background desktop use. The snapshot includes FP32 block checkpoints.

| Buffers | Old 4K | BF16 GPU 4K | Old 8K | BF16 GPU 8K |
| --- | ---: | ---: | ---: | ---: |
| Persistent values, scales and block boundaries | 948 | 468 | 1,748 | 884 |
| Recomputed values, paired MLP storage and attention scratch | 364.50 | 268 | 717.00 | 524 |
| Transient work, gradient arena, BF16 conversion and carry | 908 | 264 | 1,804 | 512 |
| Total | 2,220.50 | 1,000 | 4,269.00 | 1,920 |

The [decoder](native/decoder.cu) keeps the incoming gradient in a separate buffer during recomputation. Temporary projections can then reuse gradient storage. The gate and up pair shares storage with attention workspace. BF16 checkpoints halve the remaining block storage. This rounding affects training, so check validation quality on your data.

### Development runs at 4K

The [original buffer capacities](results/swage-sdpa-act-before.json) were measured on the previous decoder before training. The first change shared MLP and attention storage, fused RMSNorm and conversion to BF16 and added host storage. The second added compact GPU checkpoints. Both predate the fused LoRA addition, reuse of the Q, K and V projection buffer and per-process sampling.

| Run | Engine and residual storage | Warm tok/s | Process GiB | NVML delta GiB | Wall s | Max loss gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [First](results/swage-sdpa-act-4096.json) | Swage FP32 host | 1550.81 | n/a | 4.236 | 27.49 | 0.017875 |
| [First](results/swage-sdpa-act-4096.json) | Swage FP32 GPU | 524.19 | n/a | 5.955 | 51.16 | 0.016323 |
| [First](results/swage-sdpa-act-4096.json) | PyTorch | 399.61 | n/a | 5.561 | 80.92 | ref |
| [Second](results/swage-sdpa-act-gpu-4096.json) | PyTorch | 891.40 | n/a | 4.463 | 65.63 | ref |
| [Second](results/swage-sdpa-act-gpu-4096.json) | Swage BF16 GPU | 255.76 | n/a | 4.993 | 86.10 | 0.015506 |
| [Second](results/swage-sdpa-act-gpu-4096.json) | Swage FP32 GPU | 420.29 | n/a | 5.320 | 68.76 | 0.015768 |

The first GPU run slowed from 2.68 to over seven seconds per step. In the second comparison Swage lost on both throughput and device-wide peak. Its BF16 step times ranged from 2.87 to 16.41 seconds. Background load on this desktop makes these timings unsuitable for attributing speed changes to one kernel. The [reproduction commands](native/LLM.md#compare-training-backends) use the final implementation.

## Automatic attention

The [optional Windows build](native/LLM.md#automatic-attention-selection) runs the built-in CUDA kernel, [cuDNN SDPA](native/sdpa_cudnn.cpp) and [CUTLASS fused attention](native/sdpa_cutlass.cu) on the actual GPU. The [selector](native/sdpa_select.cuh) uses the decoder's batch size, head layout, sequence length, checkpointing and CUDA Graph settings. The default workspace cap is 256 MiB. Each result file records the selected plan, candidate times, workspace and relative errors.

We tested BF16 LoRA on one RTX 3060 using an isolated process for each framework. Swage ran without importing PyTorch. The PyTorch control used Transformers, PEFT, SDPA, CUDA Graphs and fused AdamW. Both used batch size one, rank four on Q and V, activation checkpointing, 256-token loss slices and identical random token IDs. [Reproduction commands](native/LLM.md#compare-training-backends) include both checkpoints.

### Speed and GPU memory

Each run used seven updates. Warm throughput is the input length divided by the median of the final three step times. Setup, probe and graph capture are excluded from warm throughput. JSON also records setup, per-step times and wall time including model loading.

The parent process polled NVML about every 10 ms from before process startup until results arrived. Peak is the largest observed increase in used GPU memory relative to the baseline before each worker. It includes library initialization, tuning and other desktop activity, and it can miss brief spikes. Live is the increase with the model and graph still allocated after the final update. These numbers use a different baseline from the in-process studies below.

| Model and context | First | Auto pick | Swage tok/s | PyTorch tok/s | Peak GiB, Swage / PyTorch | Live GiB, Swage / PyTorch | Max loss gap |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-3B 2,048](results/swage-sdpa-qwen-2048.json) | PyTorch | cuDNN | 858.03 | 177.58 | 7.717 / 7.978 | 6.955 / 7.034 | 0.011324 |
| [Qwen2.5-3B 2,048](results/swage-sdpa-qwen-reverse-2048.json) | Swage | cuDNN | 850.75 | 744.32 | 7.536 / 8.000 | 7.524 / 7.290 | 0.011243 |
| [SmolLM2-1.7B 4,096](results/swage-sdpa-smol-4096.json) | Swage | cuDNN | 350.60 | 388.82 | 6.173 / 4.568 | 5.410 / 4.372 | 0.017441 |
| [SmolLM2-1.7B 4,096](results/swage-sdpa-smol-reverse-4096.json) | PyTorch | cuDNN | 1585.50 | 1209.58 | 5.787 / 4.786 | 5.661 / 4.658 | 0.014103 |
| [SmolLM2-1.7B 8,192](results/swage-sdpa-smol-8192.json) | PyTorch | cuDNN | 1196.68 | 746.93 | 8.239 / 6.633 | 7.388 / 5.939 | 0.034937 |
| [SmolLM2-1.7B 8,192](results/swage-sdpa-smol-reverse-8192.json) | Swage | cuDNN | 1451.19 | 873.32 | 7.676 / 6.260 | 7.476 / 6.222 | 0.036484 |

The next table reports attention probe medians, the selected scratch allocation and cumulative time for the seven updates. Update totals include graph capture and warm-up. They exclude model loading and upfront tuning.

| Run | Native ms | cuDNN ms | CUTLASS ms | Selected workspace MiB | Seven updates in seconds, Swage / PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048, PyTorch first | 14.092 | 5.740 | 17.508 | 48.12 | 45.23 / 88.63 |
| 2,048, Swage first | 13.635 | 5.150 | 17.120 | 48.12 | 17.09 / 25.11 |
| 4,096, Swage first | 118.566 | 64.754 | 108.861 | 64.50 | 61.74 / 77.35 |
| 4,096, PyTorch first | 33.323 | 16.703 | 27.101 | 64.50 | 18.10 / 22.57 |
| 8,192, PyTorch first | 168.354 | 73.249 | 122.556 | 129.00 | 132.45 / 143.39 |
| 8,192, Swage first | 128.419 | 61.457 | 102.418 | 129.00 | 39.61 / 58.99 |

cuDNN won the attention probe in all six trials. CUTLASS beat the built-in kernel in the final 4K and 8K probes. Both external kernels passed the numerical check. The training comparison reports the selected backend. The CUTLASS column measures attention forward, recomputation and backward only.

On Qwen2.5-3B at 2,048 tokens, Swage recorded a lower sampled peak in both trials. Live memory changed direction between trials. On SmolLM2 at 4,096 tokens, Swage trailed the PyTorch control under high desktop load and led in the repeat. Swage used more memory in both 4K trials.

Desktop contention affected timings substantially. The unchanged PyTorch 2K control ranged from 177.58 to 744.32 tokens/s. The first 8K trial recorded 1,196.68 versus 746.93 warm tokens/s. Wall time including process startup, model loading, tuning and updates was 154.55 versus 154.68 seconds.

Treat these as short observations on a shared GPU. They do not establish a consistent speed ratio or a general VRAM advantage.

The 8K repeat recorded 1,451.19 versus 873.32 warm tokens/s and wall times of 52.85 versus 71.93 seconds. Swage used 1.41 GiB more sampled peak memory. The maximum absolute loss gap across the six comparisons stayed below 0.037.

In a [separate CLI test](results/swage-sdpa-demo.json), we forced each vendor on SmolLM2-135M with the 12 uppercase prompts from `native/lm_example.py`. Both completed 12 updates and reduced validation loss. The small validation set only checks the training path.

PyTorch 2.11.0 used its bundled CUDA 12.8 and cuDNN 9.19 runtime. The native build used CUDA 13.5, cuDNN 9.29, frontend 1.35.1 and CUTLASS 4.9.0. We requested SDPA from PyTorch and left its internal kernel choice to PyTorch.

### Selection checks

The selector checks 2,048 deterministic samples each from the output and the Q, K and V gradients. It compares against the native BF16 kernel and folds grouped gradients before comparison. The maximum relative L2 threshold is 0.04 per tensor. This guards against gross errors. It cannot prove equivalence or predict convergence. The training harness separately checks the maximum absolute loss gap against 0.1.

The first 2K and 4K trials measured candidates consecutively. We then rotated the order of the five timed samples, checked graph replay before selection and enabled split-key CUTLASS backward for width 64. Both engine order and implementation changed on the repeats. Timing includes any key and value expansion inside the CUTLASS adapter. The selector optimizes the attention stage only. A full training step also runs the MLP, projections, loss and optimizer.

## Long-context training

We fine-tuned rank-4 Q and V adapters on a 12 GB RTX 3060 with batch size one. The native runtime has no PyTorch dependency. The comparison uses Transformers, PEFT, PyTorch SDPA and fused AdamW. Both paths use BF16, CUDA Graphs, block checkpointing and a frozen output head processed in slices of 256 tokens. Both see the same randomly generated token IDs, masked targets and adapter initialization. [Run the comparison](native/LLM.md#reproduce-long-context-measurements).

### Throughput and memory

Each link contains all seven steps. Warm throughput divides input length by median step time after four warm-up steps. The last column measures the largest absolute difference in per-step training loss. GPU memory is the change in device-wide free memory from before model loading to the final live step. It includes other activity and allocator effects and cannot establish peak VRAM.

| Model and input tokens | First engine | Swage tokens/s | PyTorch tokens/s | Swage GiB | PyTorch GiB | Max loss gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen2.5-3B, 2,048](results/swage-long-qwen-2048.json) | PyTorch | 767.49 | 533.42 | 8.465 | 7.326 | 0.0114178 |
| [Qwen2.5-3B, 2,048](results/swage-long-reuse-qwen-2048.json) | Swage | 785.37 | 719.49 | 7.332 | 7.298 | 0.0107500 |
| [Qwen2.5-Coder-3B, 2,048](results/swage-long-coder-2048.json) | PyTorch | 900.04 | 776.88 | 7.490 | 7.326 | 0.0174748 |
| [Qwen2.5-Coder-3B, 2,048](results/swage-long-reuse-coder-2048.json) | Swage | 773.72 | 793.32 | 7.332 | 7.298 | 0.0170065 |
| [SmolLM2-1.7B, 4,096](results/swage-long-smol-4096.json) | PyTorch | 1368.36 | 1174.77 | 5.568 | 4.597 | 0.0167721 |
| [SmolLM2-1.7B, 4,096](results/swage-long-reuse-smol-4096.json) | Swage | 1378.82 | 1086.37 | 5.478 | 4.582 | 0.0148686 |
| [SmolLM2-1.7B, 8,192](results/swage-long-smol-8192.json) | PyTorch | 724.99 | 850.51 | 7.490 | 5.804 | 0.0316417 |

For each model at 2,048 and 4,096 tokens, the PyTorch-first run used Swage with paired MLP projections. The Swage-first run used the final code, which also reuses BF16 scratch and writes the loss gradient directly in BF16. The 8,192-token run used the final code. Order and implementation both changed, so keep the individual results separate. Reversing the engine list also reverses the loss reference in the JSON. The absolute gap above is symmetric.

At 2,048 tokens both Qwen2.5-3B trials favored Swage on warm throughput. The Coder result changed direction across runs. Each final Qwen run used about 34 MiB more resident memory than PyTorch, a small difference on a shared GPU. Both 4,096-token runs favored Swage for speed and PyTorch for memory.

At 8,192 tokens Swage completed training and trailed PyTorch in both metrics. The full seven steps took 69.08 seconds on Swage including tuning versus 58.91 seconds on PyTorch. These totals include warm-up and capture and exclude model loading.

Use these measurements as a guide for a local test. Both Qwen checkpoints use the same architecture. The comparison covers LoRA on one GPU. It cannot establish full-parameter speed or performance on other hardware.

On a [small export test](results/swage-long-qwen-long-demo.json), Swage trained 921,600 Qwen2.5-3B adapter parameters for six updates on 12 uppercase prompts. Validation loss fell from 0.67687 to 0.50998. Native reload reproduced the final loss. Transformers and PEFT in BF16 gave 0.57740, an absolute gap of 0.06742.

This passed the 0.1 smoke-test tolerance. The difference is material and the validation set has only 12 supervised tokens. This test checks that the adapter loads and runs. It gives little evidence of downstream quality.

### Isolated attention

[CUDA events](results/swage-long-kernel.json) time one forward and all three input gradients on eight heads of width 64. The [benchmark](native/bench_flash.cu) alternates order for eight pairs after one warm-up per kernel. Both kernels receive identical BF16-representable inputs. The [old implementation](native/flash.cuh) runs in FP32. The [new implementation](native/flash_bf16.cuh) uses BF16 Tensor Core operations and FP32 accumulation. These speedups include the change in precision.

| Tokens | Earlier FP32, ms | BF16, ms | Speedup |
| ---: | ---: | ---: | ---: |
| 512 | 1.770 | 0.281 | 6.29x |
| 1,024 | 6.355 | 0.736 | 8.63x |
| 2,048 | 23.094 | 2.032 | 11.36x |
| 4,096 | 89.688 | 7.227 | 12.41x |
| 8,192 | 369.188 | 28.004 | 13.18x |

The largest relative L2 error across outputs and Q, K and V gradients was below 0.00174. These timings exclude QKV packing, projections, the output head, optimizer and transfers. They compare two Swage kernels. They cannot predict a full step or a speedup over PyTorch. See [FlashAttention-2](https://arxiv.org/abs/2307.08691) for the algorithm and the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-instructions) for warp-level matrix instructions.

### Development measurements at 1,024 tokens

Each row uses SmolLM2-1.7B. The first four links also include separate Swage runs with block checkpointing. The columns below use the standard PyTorch graph and Swage without checkpointing.

| Stage | Warm samples per engine | PyTorch tokens/s | Swage tokens/s | Swage GiB |
| --- | ---: | ---: | ---: | ---: |
| [Original FP32 Flash kernel](results/swage-long-base-1024.json) | 1 | 1351.42 | 816.69 | 7.342 |
| [Stream frozen logits](results/swage-long-chunk-1024.json) | 3 | 2077.14 | 1057.48 | 6.990 |
| [Use BF16 Tensor Cores](results/swage-long-mma-1024.json) | 8 | 2050.20 | 1999.10 | 6.695 |
| [Combine frozen MLP projections](results/swage-long-smol-1024.json) | 8 | 1844.72 | 1266.52 | 5.860 |

The last two stages ran twice in opposite orders. Combining projections reduced memory. Its median throughput fell, with warm step medians of 1.313 and 0.496 seconds across the two rounds. The shared desktop showed substantial timing variation even for unchanged controls. Treat these as short engineering trials. They do not establish convergence or response quality.

In an [earlier checkpointed Qwen2.5-3B trial](results/swage-long-qwen-1024.json) before combining the projections, Swage trailed PyTorch at 713.46 versus 798.95 tokens/s. It used more GPU memory, 8.480 versus 7.041 GiB.

## BF16 and FlashAttention

The following short-context numbers describe the earlier build at commit `f0dfd84`. The current BF16 path uses the Tensor Core kernel above.

[Swage Native](native/LLM.md#bf16-and-flashattention) supports mixed BF16, a tiled causal FlashAttention kernel and optional cuBLASLt kernel selection. All runs below use rank-4 LoRA on Q and V, batch size one and fixed token shapes.

### Warm throughput

The table reports input tokens per second. Higher is faster. Both frameworks use BF16 projection inputs, FP32 adapter weights and CUDA Graphs. Swage keeps FP32 attention arithmetic. The reference uses Transformers with PyTorch SDPA. Swage selects projection kernels before the timed updates.

| Model and input length | PyTorch graph | Swage dense | Swage FlashAttention |
| --- | ---: | ---: | ---: |
| [TinyLlama 1.1B, 32](results/swage-bf16-1.1b-32.json) | 1127.5 | n/a | 1252.9 |
| [TinyLlama 1.1B, 128](results/swage-bf16-1.1b-128.json) | 2653.2 | 2704.4 | 2461.9 |
| [SmolLM2 1.7B, 32](results/swage-bf16-1.7b-32.json) | 795.2 | n/a | 818.7 |
| [SmolLM2 1.7B, 128](results/swage-bf16-1.7b-128.json) | 1702.1 | 1850.5 | 1740.8 |
| [SmolLM2 1.7B, 512](results/swage-bf16-1.7b-512.json) | 1962.1 | 1984.8 | 1382.8 |

At 32 tokens we also tested Swage without tuning. Dense attention reached 1034.4 tokens/s on TinyLlama and 757.6 on SmolLM2. FlashAttention reached 1147.1 and 798.8 respectively. We did not measure tuned dense attention at 32 tokens in this final suite.

On TinyLlama at 32 tokens, PyTorch eager recorded 132.2 tokens/s, Accelerate 133.3 and Lightning Fabric 186.2. Host timings varied substantially. The median eager step took 164 ms in one round and 480 ms in the other. The graph control is the stronger baseline here.

### Setup cost and GPU memory

The table shows the median change in free device memory in GiB while the trained model and graph were still live. Lower is better. This device-wide snapshot includes allocator and library effects. Other processes can change it. It does not measure peak usage.

| Model and input length | PyTorch graph | Swage dense | Swage FlashAttention |
| --- | ---: | ---: | ---: |
| TinyLlama 1.1B, 32 | 2.299 | n/a | 2.180 |
| TinyLlama 1.1B, 128 | 2.500 | 2.510 | 2.516 |
| SmolLM2 1.7B, 32 | 3.580 | n/a | 3.363 |
| SmolLM2 1.7B, 128 | 3.816 | 3.801 | 3.814 |
| SmolLM2 1.7B, 512 | 4.926 | 6.100 | 5.523 |

In a [separate pilot](results/swage-bf16-resident.json), we compared the previous FP32 build with the first BF16 implementation. At 32 tokens, the SmolLM2-1.7B resident delta fell from 6.791 GiB to 3.404 GiB. We sampled free memory before loading the model and after the final step.

Tuning costs time on every launch. For 20 SmolLM2 steps at 32 tokens, Swage with FlashAttention spent 0.820 s on updates and 0.471 s on tuning. Their combined time of 1.291 s exceeded PyTorch's 1.206 s. Skipping tuning reduced the Swage total to 0.954 s. The [earlier ablation](results/swage-bf16-ablation.json) includes a case where tuning dense attention reduced warm throughput.

### Activation checkpointing

A [separate 512-token run](results/swage-bf16-checkpoint.json) used `--checkpoint-blocks` on SmolLM2-1.7B. Recomputing each block during backward reduced the Swage memory footprint. The reference repeated PyTorch SDPA without activation checkpointing. We did not benchmark PyTorch checkpointing.

| BF16 graph | Resident delta (GiB) | Warm input tokens/s |
| --- | ---: | ---: |
| PyTorch SDPA | 4.926 | 2110.9 |
| Swage dense with recomputation | 3.943 | 1414.8 |
| Swage FlashAttention with recomputation | 3.906 | 1064.8 |

Dense attention with recomputation used about 38 MiB more than the tiled version and ran faster. Even the PyTorch control changed from 1962.1 to 2110.9 tokens/s between the two suites. Small differences in throughput deserve a longer run on dedicated hardware.

### Measurement protocol

Each case ran twice in opposite engine orders on the same Windows RTX 3060. The 32-token trials used 20 steps, the 128-token trials used 12 and the 512-token trials used eight. Throughput divides input length by median step time after excluding four warmup steps. Total step times include capture, input copies and one loss read per step. They exclude loading weights, validation, export and tokenization. Tuning times appear separately in the raw records.

Each engine saw the same seeded input IDs, initial weights and masks. We checked every loss against PyTorch graphs with a tolerance of 0.1 in absolute mean token loss. BF16 rounding and different accumulation paths produce numerical differences. Two short trials on a shared desktop cannot establish a general speed ranking or time to useful quality.

### Validation and portability

The [text tests](results/swage-bf16-validation.json) used the same 12 training pairs and four held-out pairs as the FP32 smoke test. Validation loss fell from 2.032 to 1.802 for SmolLM2 and from 3.070 to 2.651 for TinyLlama.

The 135M full update run showed a regression in mixed precision. Its validation loss rose from 4.01076 to 4.01222. Reloading the FP32 master weights gave 3.67334. The precision used for evaluation can change checkpoint rankings.

Swage and Transformers with PEFT reloaded all three exports in FP32. Their validation losses differed by less than 0.000001. This checks interoperability on 13 to 17 supervised tokens per run. It does not establish model quality.

See [reproduction commands](native/LLM.md#reproduce-the-earlier-bf16-benchmarks) for the training and measurement setup.

## Language models

Swage Native runs the decoder in C++ and CUDA without PyTorch. The reference engines use Transformers 5.18.0 with PyTorch 2.11.0+cu128, SDPA and PEFT 0.22.0 for LoRA. Accelerate 1.16.0 and Lightning Fabric 2.6.1 wrap the same eager model and optimizer. We also measured a direct PyTorch CUDA Graph and uncaptured Swage.

### Training throughput

Median warm throughput in input tokens per second on one RTX 3060. Higher is faster. Compare engines within one column. Each column has its own model, update type and sequence length.

| Engine | SmolLM2-135M full | SmolLM2-135M LoRA | SmolLM2-1.7B LoRA |
| --- | ---: | ---: | ---: |
| PyTorch eager | 519.85 | 738.14 | 404.54 |
| Accelerate | 500.31 | 739.25 | 424.78 |
| Lightning Fabric | 625.68 | 702.95 | 410.54 |
| PyTorch CUDA Graph | 1883.62 | 3300.05 | 483.76 |
| Swage Native | 1773.85 | 2932.45 | 467.42 |
| Swage Native CUDA Graph | 2073.02 | 3889.64 | 469.73 |

- [135M raw results](results/swage-lm.json) cover six rotations of all engines, 12 updates per trial and 64 input tokens per update. Native graphs led the PyTorch graph in five of six full-training rounds and all six LoRA rounds.
- [1.7B raw results](results/swage-lm-1.7b.json) cover two opposite engine orders, eight updates per trial and 32 input tokens per update. PyTorch graphs led both rounds. Swage graph throughput was 2.9% lower. Median total time for eight updates was 0.739 s for Swage graphs and 0.622 s for PyTorch graphs. Accelerate and Fabric also finished those eight steps faster than Swage.

Each trial starts from the same pretrained weights and uses FP32, batch size one and fused AdamW. LoRA uses identical rank-4 matrices on query and value projections. Input IDs come from a seeded generator. Each step masks zero to three targets at the start. An absolute loss tolerance of 0.01 applied to each step against eager PyTorch. The largest observed difference was 0.0000019678993830041236.

We divide sequence length by median step time after excluding the first four updates. Timing includes the input copy, forward pass, backward pass, optimizer update and synchronized loss read. Total times include graph capture. Both measures exclude model loading, tokenization, validation and checkpoint writes. The native build uses CUDA 13.5. Library versions and other activity on the shared desktop can affect timing.

These short, single-sequence trials do not measure long-context training, mixed precision or time to a target quality.

### Text training and export checks

[Run records](results/swage-lm-validation.json) cover 12 training examples and four held-out examples from the [formatting task](native/lm_example.py). Only 13 held-out tokens contribute to validation loss. These checks test training and interoperability. They cannot establish language quality.

| Run | Trainable parameters | Initial validation loss | Best validation loss |
| --- | ---: | ---: | ---: |
| Random initialization, two layers | 6,636,160 | 10.86134 | 9.61864 |
| SmolLM2-135M full fine-tuning | 134,515,008 | 4.01358 | 3.67044 |
| SmolLM2-135M LoRA | 230,400 | 4.01358 | 3.50521 |
| SmolLM2-1.7B LoRA | 786,432 | 2.03439 | 1.80683 |

Transformers and PEFT reloaded all four exports. The maximum absolute validation loss difference was 0.0000020976249990312112. The 135M adapter run resumed at step six. After step twelve, all 120 adapter tensors and both AdamW moment buffers matched an uninterrupted run exactly.

See the [native language model guide](native/LLM.md) for setup, model revisions and reproduction commands.

## Native CUDA preview

The [standalone engine](native/README.md) trains dense classifiers without PyTorch. We compared it with PyTorch 2.11.0+cu128 on the same Windows RTX 3060. The native build uses CUDA Toolkit 13.5 and cuBLAS. Different library versions and host overhead can affect results.

Both columns use CUDA Graphs, FP32, identical initial weights, the same row order and AdamW. Each experiment trains on 16,384 synthetic examples for three epochs. The first two shapes train all layers. The last shape trains only the classifier head on a randomly initialized frozen body.

### Warm epoch time

Median milliseconds across epochs two and three in four rotations. Lower is better. The transfer mode copies the dataset from host memory every epoch. Resident mode reuses the first copy. The last two rows show a separate run with and without cached features on both engines.

| Widths | Batch | Mode | PyTorch graph (ms) | Swage Native graph (ms) |
| --- | ---: | --- | ---: | ---: |
| 32 / 64 / 8 | 128 | Transfer | 9.104 | 5.447 |
| 32 / 64 / 8 | 128 | Resident | 8.200 | 4.516 |
| 128 / 256 / 128 / 32 | 128 | Transfer | 16.458 | 13.863 |
| 128 / 256 / 128 / 32 | 128 | Resident | 16.257 | 9.856 |
| 256 / 512 / 256 / 64 | 256 | Transfer | 14.739 | 18.561 |
| 256 / 512 / 256 / 64 | 256 | Resident | 8.333 | 8.860 |
| 256 / 512 / 256 / 64 | 256 | Resident, repeat | 8.258 | 6.950 |
| 256 / 512 / 256 / 64 | 256 | Resident, cached | 4.831 | 2.169 |

Swage lost both head-only comparisons in the first run. The uncached resident result changed direction in the repeat. The shared desktop showed substantial timing variation. Caching needs extra GPU memory and assumes fixed features and row order. The first cached epoch took 23.828 ms for Swage and 46.561 ms for PyTorch, including setup.

The [main results](results/swage-native.json) and [cache study](results/swage-native-cache.json) include all trials, eager controls and first-epoch times. Timers include model setup in the first epoch and one synchronized loss read per epoch. They exclude process startup, library initialization, synthetic data generation, validation, checkpoint writes and export. The Python reference iterates over batches in Python. Swage iterates in C++. These timings compare implementations of the training epoch.

### Numerical checks

All five-step checks passed, including the final three-row batch. Absolute tolerances were `1e-4` for weights, `1e-5` for loss and first moments, and `1e-6` for second moments. Longer training produced different weights. The middle network reached a maximum absolute weight difference of `0.025980014353990555` after 384 updates. Its predictions agreed on 254 of 256 held-out inputs.

Both engines achieved the same held-out accuracy on each synthetic task. The three scores were 194/256, 149/256 and 20/256. The low head-only score reflects the limited experiment with a random frozen body. These measurements do not establish an advantage for language models or time to a target quality.

## Swage 0.2.0 and gradient accumulation

Each optimizer update combines four equal microbatches. Each trial performs 24 optimizer updates on 96 microbatches. The synthetic workloads use FP32, deterministic algorithms and fused AdamW. All five engines saw the same data, initialization and update order. Timing includes three real warmup updates and graph setup. The first five updates are timed separately in the raw files.

### Five training loops

Median seconds across five rotations. All [100 trials](results/swage-accumulation.json) matched every reference loss, model and optimizer digest. Accelerate and Fabric use their own backward call in a shared accumulation loop. The references use eager execution. These comparisons include the benefit of CUDA Graphs and do not establish a general advantage over native graph implementations.

| Model | PyTorch | Accelerate | Fabric | Swage Loop | Swage Replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causal decoder | 1.8183921999880113 | 1.8177911000093445 | 1.724958200007677 | 1.8868238999857567 | 0.6271487000049092 |
| BERT LoRA | 1.904383399989456 | 1.899768800009042 | 1.9524363999953493 | 1.8318336999509484 | 0.6024564999970607 |
| ResNet-18 | 1.7623919999459758 | 1.5135013000108302 | 1.4236981000285596 | 1.5100738999899477 | 1.0337299999664538 |
| Audio CNN | 0.4280899000004865 | 0.4193181999726221 | 0.4051315999822691 | 0.4042189000174403 | 0.2256251000217162 |

Replay was faster on these fixed inputs but used more incremental memory than eager Swage on all four models. Eager Swage took longer than plain PyTorch on the causal decoder. The shared desktop had other active jobs, so compare times only within a suite.

### Upgrade comparison

[Four alternating rotations](results/swage-releases.json) use the actual Loop class from the [0.1.0 wheel](https://github.com/codepawl/swage/releases/tag/v0.1.0) against Replay from this checkout. All 32 runs matched the reference. Columns show median elapsed seconds and median peak allocated bytes above the resident input baseline. The optimizer and microbatches are identical. The new graph path is opt-in. Upgrading an existing Loop call alone does not activate it.

| Model | 0.1.0 Loop seconds | 0.2.0 Replay seconds | Loop bytes | Replay bytes |
| --- | ---: | ---: | ---: | ---: |
| Causal decoder | 1.7162162000022363 | 0.603165850014193 | 62349312.0 | 62393344.0 |
| BERT LoRA | 2.1526876499701757 | 0.7105633500032127 | 25592832.0 | 26793984.0 |
| ResNet-18 | 1.453445199993439 | 1.2878916000190657 | 222044160.0 | 222692352.0 |
| Audio CNN | 0.39558964999741875 | 0.19559810002101585 | 13867008.0 | 14908416.0 |

To reproduce from PowerShell with uv on a CUDA machine, use fresh output names.

```powershell
pwsh -File scripts/run_swage.ps1 -Name micro2 -Strict -Steps 24 -Rounds 5 -Accumulation 4
pwsh -File scripts/run_swage.ps1 -Name upgrade2 -Strict -Steps 24 -Rounds 4 -Accumulation 4 -ReleasePair
```

## Single-batch baseline for 0.1.0

The eager loop accepts an arbitrary scalar PyTorch loss. The replay loop captures forward, backward and fused AdamW together. The first three updates warm up on a side stream. There is no host loss read at each step. A direct PyTorch graph produced similar performance, so the measured benefit comes primarily from graph capture.

## Strict comparison

Median elapsed seconds over five rotations of 96 updates. The timer begins before optimizer construction and framework wrapping. It includes warmup, capture and the final device synchronization. Each method occupied every position once. All 100 trials matched the untimed PyTorch reference exactly on all 96 losses, final parameters and buffers, AdamW counters and both moment tensors. [Raw measurements](results/swage-strict.json).

| Model | PyTorch | Accelerate | Fabric | Swage Loop | Swage Replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causal decoder | 0.7263134000240825 | 0.7601725999847986 | 0.7102261999971233 | 0.7315341000212356 | 0.3749132999801077 |
| BERT LoRA | 0.8175487000262365 | 0.8851905000046827 | 0.827954700042028 | 0.8021344000007957 | 0.31665629998315126 |
| ResNet-18 | 1.0335802999907173 | 1.0394204999902286 | 1.0261280999984592 | 1.024889299995266 | 0.984023500001058 |
| Audio CNN | 0.18193319998681545 | 0.2445991999702528 | 0.19236809998983517 | 0.1756094999727793 | 0.16304940002737567 |

These are fixed-shape, device-resident FP32 microbenchmarks. There is no dropout, scheduler, gradient clipping, metric synchronization between individual steps or data transfer pipeline. The benchmark instantiates Accelerate and Fabric once outside the timer. It excludes library imports, model construction, transfer of model and batches, and hashing.

Each trial clones the same initial model and resets the optimizer and RNG. Eight synthetic batches cycle in order. We time the first five updates separately and also retain throughput after those steps. No pretrained weights were loaded.

## Direct graph control

Median seconds over four alternating rotations of 96 steps. The [direct PyTorch control](scripts/bench_swage.py) implements static input copies, three warmup updates, capture and replay with the same optimizer. All 32 runs matched the eager reference. [Raw measurements](results/swage-paired.json).

| Model | PyTorch graph | Swage Replay |
| --- | ---: | ---: |
| Causal decoder | 0.37694730001385324 | 0.3770004499820061 |
| BERT LoRA | 0.31629769995925017 | 0.31207949997042306 |
| ResNet-18 | 0.979125150013715 | 0.9857992500183173 |
| Audio CNN | 0.15910710001480766 | 0.15853049998986535 |

Swage was slightly slower on the causal decoder and ResNet-18 and slightly faster on BERT LoRA and audio. Differences of this size on a shared desktop do not establish a speed ranking. Use replay when fixed shapes and optimizer settings permit. Keep the eager loop when inputs or learning rates vary.

## Workloads and memory

The language decoder uses a causal mask, four transformer blocks and a next-token loss. The BERT classifier tunes rank-eight PEFT adapters on query and value plus its classification head. ResNet-18 uses ten classes. The one-dimensional CNN classifies synthetic waveforms into twelve classes. All except BERT train every parameter.

| Model | Input | Parameters | Tuned | PyTorch bytes | Replay bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Causal decoder | 8 x 96 | 1331712 | 1331712 | 57058816 | 57029120 |
| BERT LoRA | 8 x 96 | 1155208 | 16900 | 25563648 | 26707968 |
| ResNet-18 | 8 x 3 x 64 x 64 | 11181642 | 11181642 | 196774400 | 195418112 |
| Audio CNN | 16 x 1 x 4096 | 146092 | 146092 | 13323776 | 13540352 |

Memory columns show median extra PyTorch allocation in bytes from immediately before moving a cloned model to the device through its last update. CUDA context, driver memory, cached allocator reservations and the resident inputs are outside this delta. The first graph grew persistent device allocation on the causal task. Reusing the same side stream stabilized subsequent measurements. The JSON retains absolute peak and starting allocation. Replay uses more incremental memory on BERT and audio.

## Experiments that changed the protocol

- The [ten-step smoke run](results/swage-smoke.json) passed 20 of 20 trials. Replay took longer than direct eager PyTorch on BERT, ResNet-18 and audio.
- The [first 96-step run](results/swage-matrix.json) passed 97 of 100 trials. The causal task diverged in Replay rounds two and five and Fabric round five. Its first differing loss was at step 21, 64 and 9 respectively. We exclude those series from speed claims. The peak increased after new side streams, so that run cannot support cross-engine memory comparisons.
- The strict repeat required deterministic algorithms, set CUBLAS_WORKSPACE_CONFIG to `:4096:8`, reused a stream and recorded incremental bytes. These changes were made together. The strict causal baseline was slower than the prior baseline. We cannot identify a single cause for the earlier differences.
- The [PyTorch CUDA Graphs guidance](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-graphs) informed stream handling, static storage and capture restrictions. The measurements are specific to the installed stack recorded below and in each JSON file.

The PyTorch suite used `torch 2.11.0+cu128`, `CUDA 12.8`, `accelerate 1.16.0` and `fabric 2.6.1`. Models used `transformers 5.18.0`, `peft 0.22.0` and `torchvision 0.26.0+cu128`.

## Reproduction

See [setup](README.md). The original smoke used `-Steps 10 -Rounds 1` and the failed matrix used `-Steps 96 -Rounds 5`, both without `-Strict`. Use fresh result names. The first two files predate the optional stream parameter and additional memory fields.

The archived benchmark files use the release name for the framework and eager engine. All numerical data, reference digests, errors and run order are unchanged.
