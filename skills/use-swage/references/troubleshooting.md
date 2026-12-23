# Troubleshooting and Memory Flags

## CUDA runtime auto-fetch

`swage` inspects `swage_native.dll` or `libswage_native.so` to detect CUDA `12` or `13`. On first run, it fetches missing `cublas` and `cublasLt` wheels (and `cudart` if needed) from PyPI into `<cache>/cuda-rt/cu<M>`, verifies SHA-256, supports HTTP `Range` resume, and deletes temp wheels.

- Disable auto-fetch with `SWAGE_NO_AUTO_CUDA=1` or `HF_HUB_OFFLINE=1`.
- Override the native library path with `--lib <path-to-dll-or-so>`.
- If the library fails to load, confirm `swage` sits next to `swage_native.dll` or `libswage_native.so`.

## VRAM and Windows WDDM

`swage` cross-checks `cudaMemGetInfo` against `nvidia-smi` to respect real free VRAM when desktop apps hold GPU memory.

If `--fit` still runs tight, close GPU-heavy apps or apply manual offload flags:

| Flag | Effect |
| --- | --- |
| `--vram-gb G` / `--ram-gb G` | Override detected budgets for `--fit` |
| `--checkpoint-layers N` | Checkpoint only the first `N` layers |
| `--host-checkpoints` | Keep block checkpoints in RAM (`bf16-host`) |
| `--async-checkpoints` | Overlap host checkpoint transfers on a second CUDA stream |
| `--host-embeddings` | Keep untied NF4 input embeddings in RAM |
| `--stream-embeddings` | Stream BF16 embedding rows directly from safetensors |
| `--host-layers N` | Keep the first `N` frozen NF4 blocks in pinned RAM |
| `--nf4-cache PATH` | Reuse packed NF4 projections from disk |

## HuggingFace downloads and offline runs

- Set `HF_TOKEN` for gated repositories.
- Set `HF_HUB_OFFLINE=1` to forbid network access and use cached weights only.
- Pass `--cache-dir <path>` to store weights outside the default cache directory.

## Common errors

- `Unsupported --verifier`: pass `math`, `json`, `exact`, `contains`, `cmd`, or `http`.
- `--verifier cmd requires a non-empty --verifier-cmd`: pass `--verifier-cmd`.
- `--verifier http requires a non-empty --verifier-url`: pass `--verifier-url`.
- `length > sliding_window` on `mistral`: reduce `--length` to match `sliding_window`.
- `--pack requires the native or auto attention backend`: remove `--backend cudnn` or `--backend cutlass`.
- `swage serve` returns `503`: the request wait queue hit `--max-queue`. Retry later or raise `--max-queue`.
- Detached `swage serve` stays alive after a test: kill `swage` processes cleanly and verify zero processes remain.
