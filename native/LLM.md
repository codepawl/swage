# Train and test language models with `swage` and `swage-cuda`

Use the standalone Rust `swage` binary (or the Python `swage-cuda` CLI) to fine-tune and run Llama, Mistral, Qwen2, Qwen3, and `Qwen 3.5` Dense models on NVIDIA GPUs without PyTorch. It downloads safetensors checkpoints or single-file GGUF quants (`org/repo:quant`) directly and plans memory for your GPU and RAM. It also trains LoRA or 4-bit QLoRA adapters and runs on-policy GRPO RL. It serves structured OpenAI-compatible HTTP endpoints with an embedded web console and KV-cached speculative generation.

[Install](#install-swage-and-swage-cuda) | [QLoRA](#native-4-bit-qlora) | [Pre-packed NF4](#pre-packed-nf4-checkpoints-swage-pack) | [GGUF](#native-gguf-loading-and-direct-hugging-face-pull) | [Packing](#sequence-packing) | [DPO](#single-gpu-dpo) | [GRPO](#single-gpu-on-policy-grpo-swage-grpo) | [Chat and speculative](#multi-turn-chat-and-speculative-decoding) | [Structured outputs](#structured-outputs) | [Serve](#openai-compatible-http-server-swage-serve) | [Qwen 3.5](#qwen-35-dense-hybrid-models) | [DiLoCo](#streaming-diloco-over-lan-or-tailscale) | [Benchmarks](../SWAGE-BENCH.md)

## Requirements

The current preview targets consumer NVIDIA GPUs (`sm_80..sm_120`), scaling from one GPU per worker to multi-GPU rigs (`--devices 0,1 --sync-mode diloco|exact-ddp`) and LAN/Tailscale Streaming DiLoCo without NCCL.

- Windows x64: verified on an RTX 3060 12 GB with CUDA 13.5 and Python 3.13.
- Linux x64: verified on Ubuntu 22.04/24.04 with CUDA 12.4/12.8 on `2x NVIDIA L4 24 GB` (`sm_89`). All `150/150` Rust GPU/unit tests passed with zero skips.
- Supported models: Llama, Mistral (`mistral3`/`ministral3` and sliding-window models when `--length <= sliding_window`), Phi (`phi3` fused QKV/LongRoPE), Gemma (`gemma3`/`gemma3_text`/`gemma4` GeGLU, 4-norm blocks, `1+w` RMSNorm, `embed_scale`, local/global RoPE, partial p-RoPE), Qwen2 (Q/K/V biases), Qwen3 (per-head RMSNorm, decoupled `head_dim`), `Qwen 3.5` Dense (`0.8B` to `27B`, Gated DeltaNet, `head_dim=256`, built-in `mtp.*`), MoE (`qwen3_5_moe`, `qwen3_moe`, `gpt_oss` with clamped SwiGLU, attention sinks, and `MXFP4` GGUF type 39), and `DFlash` drafts. RoPE scaling supports `linear`, `llama3`, and `yarn`.
- Weight formats: local `model.safetensors`, sharded `model.safetensors.index.json`, HF repo IDs, `swage_nf4_v1` dirs (`swage pack`), local `.gguf` (including split multi-part `*-00001-of-0000N.gguf` shards), or `org/repo:quant`. Native GGML CUDA GEMV runs `Q4_K`/`Q6_K`/`Q8_0` directly for inference (training keeps full FP32/NF4 backward).
- Native CLI exports & agent APIs: `swage merge` folds PEFT/rsLoRA adapters (including Phi-3 fused `qkv_proj`/`gate_up_proj`) into standalone BF16/FP16/FP32 safetensors, and `swage export-gguf` writes `f16`/`q8_0`/`q4_k_m` GGUF with full Phase 5 arch/MoE/post-norm metadata. `swage serve` supports `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, Prometheus `/metrics`, `logprobs`/`top_logprobs`, `n` (`1..=16`), `min_p`, `presence_penalty`, `frequency_penalty`, `minijinja` Jinja2 chat templates (`--chat-template jinja`), built-in `gemma`/`phi3`/`mistral` templates, `llguidance` `json_object`/`json_schema`/`regex`/`grammar` (Lark), `--kv-cache-quant q8_0`, PagedAttention GPU Radix page pool, disk-persisted prefix cache (`SWAGEKV1`), live per-request Multi-LoRA swapping (`--adapter-spec`/`--adapters-dir`), JIT multi-model router (`--models-dir`/`--keep-alive`), and GPU-backed `SigLIP`/`Qwen3.5-VL` `mmproj` vision towers (`--mmproj` + HTTP image prefill).
- Zero-NCCL multi-GPU & bidirectional encoders: `--device <id>` selects a CUDA device globally, `swage doctor --json` lists `devices`, `swage plan --devices 0,1 --tensor-split ...` computes `LayerSplitPlan`, `swage train --devices 0,1 --sync-mode diloco|exact-ddp` launches an in-process coordinator + workers, and `lm_prefill_stage`/`swage_peer_copy` enable layer-split inference (verified on 2 physical `NVIDIA L4` GPUs with hardware `peer_access`, `max_diff=0.0`, and `1.62x`/`1.84x` train speedup on `exact-ddp`/`diloco`). `lm_set_causal` enables bidirectional encoders (`gemma_embedding`, `modern_bert`, `bert`).
- Native training & GRPO v2 C ABI: `lm_grpo_group_v2` and `qwen35_train_grpo_seq_v2` add DAPO asymmetric Clip-Higher (`--clip-eps-low`/`--clip-eps-high`), Dr. GRPO (`--loss-type dr_grpo`), CISPO (`--loss-type cispo`), GSPO sequence-level importance sampling (`--is-level sequence`), concurrent external verifier scoring, Cosine/WSD LR schedules, and `--rslora`. Phase 4-6 add universal chunked linear CE, 8-bit blockwise AdamW (`--optim adamw8bit`), CPU+GPU hybrid MoE (`--n-cpu-moe <N>`), MoE QLoRA/GRPO backward, QAT (`--qat none|int4|fp8` symmetric INT4 and software E4M3FN FP8 STE), and zero-Python TensorBoard/W&B telemetry (`--tensorboard-dir`, `--wandb-project`, `--wandb-run`).
- CUDA runtime: `swage` fetches missing `cublas` and `cublasLt` wheels from PyPI automatically on first run. Set `SWAGE_NO_AUTO_CUDA=1` or `HF_HUB_OFFLINE=1` to disable it. Release workflows target `sm_80,sm_86,sm_89,sm_90,sm_100,sm_120,compute_120` when CUDA >= 12.8.

Sliding-window overflow beyond `sliding_window`, Turing `sm_75`, Apple Metal, AMD ROCm, and third-party prequantized safetensors formats (AWQ/GPTQ) are outside this preview.

## Install `swage` and `swage-cuda`

For the zero-Python `swage` binary, run the 1-line installer with SHA-256 verification:

```powershell
irm https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.ps1 | iex
```

```sh
curl -fsSL https://raw.githubusercontent.com/codepawl/swage/main/scripts/install.sh | sh
```

Or download the platform bundle from GitHub Releases (`swage-windows-x64.zip` or `swage-linux-x64.tar.gz`) and keep `swage` next to `swage_native.dll` or `libswage_native.so`. For AI coding agents, see [skills/use-swage/SKILL.md](../skills/use-swage/SKILL.md). To build the Rust binary from source after building the CUDA library:

```sh
cargo build --release --manifest-path rust/Cargo.toml
```

For the Python `swage-cuda` CLI, use Python 3.11 or later and a local CUDA Toolkit with `nvcc` and cuBLAS. On Windows, install Visual Studio x64 C++ tools, Git, and PowerShell 7.

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=native"
```

The installer detects your GPU architecture via `nvidia-smi` when `SWAGE_CUDA_ARCH` is unset. Set `SWAGE_CUDA_ARCH=sm_86` (or `sm_80,sm_86,sm_89,compute_89` for multi-arch with PTX fallback) to target specific GPUs. Set `CUDA_PATH` on Windows or `CUDA_HOME` on Linux if `nvcc` is outside `PATH`.

To build from a checkout instead:

- Windows: `pwsh -NoProfile -File native/build.ps1 -Arch sm_86` (add `-Vendor` for cuDNN and CUTLASS attention, accepts comma-separated `sm_XX` and `compute_XX`).
- Linux: `bash native/build.sh --arch sm_86` (accepts comma-separated `sm_XX` and `compute_XX`).

The standard wheel and release bundles include native FlashAttention only. The published 8K RTX 3060 benchmarks used the Windows `-Vendor` build with cuDNN attention.

Verify the installation with `doctor`:

```sh
swage doctor
```

Check that the JSON output reports `"ok": true`, `"step": 1`, `"torch_imported": false`, and `"python_runtime": false` (with `swage`).

## Native 4-bit QLoRA

Use `--fit` to pick the fastest NF4 configuration that fits your free VRAM and RAM. When free VRAM headroom exists, `--fit` automatically lowers `checkpoint_layers` to skip recompute on later layers. You can pass either a local directory or a HuggingFace repo ID.

1. Inspect the memory plan. For a repo ID, `plan` fetches only `config.json`.

   ```sh
   swage-cuda plan Qwen/Qwen2.5-7B --length 8192 --rank 4 --targets all --fit
   ```

   Check `fits`, `budget_bytes`, `total_host_bytes`, and `recommended` in the JSON output.

2. Train an adapter. Pass `--fit` to apply the same automatic offload settings.

   ```sh
   swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-all \
     --rank 4 --alpha 8 --targets all --length 8192 --batch 1 --lr 0.0001 --fit
   ```

   `train` downloads and caches only safetensors weights when given a repo ID. Set `HF_TOKEN` for gated models, `HF_HUB_OFFLINE=1` for cached offline runs, or `--cache-dir` to choose a custom cache folder.

   Pass `--no-tune` if you want to skip automatic cuBLASLt profiling under `--fit` (or to resume an older `--fit` checkpoint saved before auto-tuning became default).

3. Test the trained adapter directly without PyTorch.

   ```sh
   swage generate Qwen/Qwen2.5-7B "Summarize this note:" \
     --adapter runs/qwen-all/best --max-new-tokens 64 --fit
   ```

   Output streams token by token and uses KV-cache prefill plus fused `nf4::gemv` single-token decode. Pass `--temperature 0.7 --top-k 40 --top-p 0.95` for sampling. Pass `--json` to inspect `prefill_seconds`, `decode_seconds`, `decode_tokens_per_second`, `kv_cache`, and `"torch_imported": false`.

## Pre-packed NF4 checkpoints (`swage pack`)

Pack a safetensors checkpoint or `.gguf` file once into `swage_nf4_v1` (NF4-64 weights stored inside standard `.safetensors` shards alongside `swage_quant_config.json`):

```sh
swage pack Qwen/Qwen3-0.6B models/qwen3-0.6b-nf4
swage pack unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M models/qwen35-0.8b-nf4
```

One packed directory serves both inference (`generate`, `chat`, `serve`) and QLoRA training (`train`, `grpo`) without a proprietary container format. Pass `--max-shard-gb G` to control shard size (default `4.0`).

## Native GGUF loading and direct Hugging Face pull

Pass either a local `.gguf` file path or `<org>/<repo>:<quant>` directly to `download`, `plan`, `generate`, `chat`, `serve`, `train`, `grpo`, or `pack`. No external `config.json` or `tokenizer.json` is needed.

```sh
swage generate unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M "What is 17 * 23?" --chat --no-think
swage serve unsloth/Qwen3-0.6B-GGUF:UD-Q4_K_XL --port 8080 --no-think
swage download unsloth/Qwen3.5-4B-GGUF:Q4_K_M
```

- Supported GGUF architectures: `llama`, `mistral`, `qwen2`, `qwen3`, `qwen35` (Gated DeltaNet hybrid), and `qwen35moe` (inference only in Phase 1).
- Supported GGML quantization types: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, and `IQ4_XS`.
- Selector matching checks exact filenames first and skips `mmproj*` during fuzzy search. It prefers non-`UD` suffix matches and expands complete split multi-part GGUF shard sets (`*-00001-of-0000N.gguf`) automatically.
- `swage` un-permutes interleaved RoPE rows for Llama and Mistral automatically. For `qwen35`, it subtracts the pre-added `+1.0` offset from the five zero-centered RMSNorms (leaving `ssm_norm.weight` untouched) and converts `ssm_a` back to `A_log = ln(-ssm_a)`.
- Downloads support HTTP `Range` resume, LFS SHA-256 verification, and `HF_HUB_OFFLINE=1` cache hits. Do not pass `--stream-embeddings` with a GGUF file because tensors dequantize to BF16/NF4-64 at load time.

## Structured outputs

Constrain generation to valid JSON using `llguidance` grammar masks on `generate` and `serve`:

```sh
swage generate Qwen/Qwen3-0.6B "Return weather for Hanoi in JSON." --chat --no-think --json-object
swage generate Qwen/Qwen3-0.6B "Return weather for Hanoi." --chat --no-think --json-schema schema.json
```

In `swage serve`, pass `response_format: { "type": "json_object" }` or `response_format: { "type": "json_schema", "json_schema": { "schema": ... } }` on `POST /v1/chat/completions`. When thinking mode is active, grammar enforcement defers until after `</think>` so reasoning remains unconstrained.

## Sequence packing

Pass `--pack` to pack multiple short SFT sequences into one fixed-length row using deterministic Best-Fit Decreasing. It resets RoPE positions per document, isolates attention with block-diagonal tile skipping in native FlashAttention, and stays OFF by default.

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/qwen-packed \
  --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 \
  --fit --pack --target-tokens-per-step 8192
```

Use `--target-tokens-per-step N` to accumulate microbatches until reaching at least `N` supervised tokens per optimizer step. Do not combine `--target-tokens-per-step` with `--accumulate-steps` greater than 1. When `--pack` is off and rows average `<= 0.6 * length`, `swage` prints a hint on stderr suggesting `--pack`.

`--pack` requires the `native` or `auto` attention backend (it rejects `--backend cudnn` and `--backend cutlass`). Checkpoints record `pack: true` and `target_tokens_per_step` in the signature so resume stays strict.

## Single-GPU DPO

Pass `--dpo` to align a LoRA adapter with Direct Preference Optimization on one GPU. `swage` toggles `lora_enabled` off on the same frozen NF4 base model to compute reference log-probabilities once before training, avoiding a second base copy in VRAM.

Provide UTF-8 JSONL rows with `prompt`, `chosen`, and `rejected` strings:

```jsonl
{"prompt":"What color is the sky?\nAnswer:", "chosen":" Blue.", "rejected":" Green."}
```

Run DPO training with `--beta` (KL penalty, default `0.1`) and `--accumulate-steps` for larger preference groups:

```sh
swage train Qwen/Qwen2.5-7B data/dpo_train.jsonl data/dpo_valid.jsonl runs/qwen-dpo \
  --dpo --beta 0.1 --rank 4 --alpha 8 --targets all --length 4096 \
  --accumulate-steps 4 --lr 0.00001 --fit
```

`--dpo` requires `--batch 1`, positive `--rank`, and a pretrained base. It does not combine with `--pack` or `--target-tokens-per-step`. Metrics report `train_loss`, `train_reward_acc`, `train_margin`, `valid_loss`, `valid_reward_acc`, and `valid_margin`.

## Multi-turn chat and speculative decoding

Use `swage chat` for interactive multi-turn sessions that keep KV-cache and speculative state across turns. Type `/reset` to clear history, `/stats` to print throughput, or `/quit` to exit.

```sh
swage chat Qwen/Qwen3-8B --draft-model z-lab/Qwen3-8B-DFlash-b16 --no-think
swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
```

Pass `--quantize-lm-head` on `generate` to keep the output head in NF4 and cut VRAM. `chat` enables NF4 `lm_head` by default, and `--no-quantize-lm-head` opts out. `serve` defaults to BF16 `lm_head` when `--adapter` is set. Pass `--speculative` with `suffix`, `draft`, `dflash`, or `mtp` (built-in for `Qwen 3.5` Dense). Set `--draft-tokens K` to tune draft length (default `7` for `dflash`, `2` for `mtp`, `5` otherwise). Pass `--no-think` to append an empty `<think></think>` block on Qwen3 and `Qwen 3.5` chat prompts.

Use `--temperature`, `--top-k`, `--top-p`, and `--repeat-penalty` for sampling. `swage` uses sparse `O(V)` sampling and automatic adaptive fallback for weak draft steps (set `SWAGE_NO_SPEC_FALLBACK=1` to disable fallback).

## DFlash LoRA co-adaptation (`swage train-draft`)

Fine-tuning a target model with QLoRA can lower acceptance on a frozen `DFlash` draft model. Use `swage train-draft` to adapt the draft LoRA directly on the target's hidden states.

```sh
swage train-draft Qwen/Qwen3-8B z-lab/Qwen3-8B-DFlash-b16 data/train.jsonl data/valid.jsonl runs/draft-lora \
  --adapter runs/qwen-all/best --rank 8 --epochs 6 --no-think
```

Match the `--no-think` flag between target SFT and `train-draft` so both models share the same formatting. Pass `--draft-adapter runs/draft-lora` to `swage generate` or `swage chat`. By default `swage` merges LoRA into the draft weights on load with zero runtime LoRA overhead. Set `SWAGE_DFLASH_UNMERGED_LORA=1` to keep the adapter unmerged.

## Single-GPU on-policy GRPO (`swage grpo`)

Run PPO-clipped GRPO with Schulman KL penalty on one GPU without PyTorch. `swage` reuses the frozen NF4 base as the reference model alongside live `DFlash` or `Qwen 3.5` `mtp.*` rollouts.

```sh
swage grpo Qwen/Qwen3-8B data/math_train.jsonl runs/grpo-qwen3 \
  --valid data/math_valid.jsonl --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --fit --no-think --chat --verifier math --steps 16 --group-size 4 --lr 0.00005
swage grpo Qwen/Qwen3.5-4B data/math_train.jsonl runs/grpo-qwen35 \
  --valid data/math_valid.jsonl --rank 8 --targets all --fit --chat --no-think \
  --verifier math --draft-tokens 2 --steps 10 --prompts-per-step 4 --group-size 4 --lr 0.00005
```

Built-in verifiers cover `math`, `json`, `exact`, and `contains`. You can also plug in external scorers with `--verifier cmd --verifier-cmd "<command>"` or `--verifier http --verifier-url "<url>"` and `--verifier-timeout-ms` (default `10000`). External verifiers receive JSON (`prompt`, `completion`, `answer`, `verifier`, `required_keys`, `pattern`, `metadata`) and return a float or JSON object with `reward`, `score`, or `passed`. Pass `--format-bonus` to add partial reward for format tags, `--beta` for KL strength, and `--clip-eps` for PPO clipping.

On `Qwen 3.5`, `swage grpo` batches all `group_size` rollouts in parallel with CUDA Graph replay (`2 <= group_size <= 16`). Set `SWAGE_QWEN35_NO_BATCH_ROLLOUT=1` to fall back to sequential `mtp.*` rollouts, or pass `--draft-tokens 0` to disable MTP eval. By default, `--resample-max-tries 3` draws up to three replacement prompts when a group hits zero reward variance (`0` disables resampling). The best held-out adapter saves to `best/`, and `summary.json` records `optimizer_steps`, `skipped_steps`, and `resampled_groups`.

### Multi-turn environment rollouts

Pass `--env-cmd "<command>"` or `--env-url "<url>"` to run multi-turn RL loops with masked observations. Training loss applies only to tokens generated by the model.

- `--env-timeout-ms <MS>` sets the per-step timeout in milliseconds (default `15000`).
- `--max-turns <N>` sets the maximum turns per rollout (default `4` when an environment is set, else `1`).
- `--max-turn-tokens <N>` limits generated tokens per turn (default equals `--max-new-tokens`).
- See `examples/rlm/rlm_env_server.py` and `examples/rlm/rlm_client.py` for zero-dependency reference scripts.

## Qwen 3.5 Dense hybrid models

`swage` runs native CUDA inference, QLoRA SFT, and GRPO for `Qwen 3.5` Dense (`0.8B` to `9B`). The engine supports Gated DeltaNet (`conv1d k=4`), `head_dim=256` partial-RoPE gated attention, and built-in 15-tensor `mtp.*` speculative decoding.

`--fit` enables `host_embeddings` automatically for untied `9B` checkpoints so training and inference fit inside 12 GB VRAM. QLoRA supports ten linear targets: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`, and `out_proj`. Use presets `qv`, `attn`, `mlp`, or `all`, or pass a comma-separated list.

Pass `--adapter runs/qwen35-sft/best` to `swage generate` or `swage chat` for PEFT reload with or without `--speculative mtp`. On `0.8B`, prefer FP32 when exact greedy parity with vanilla is required. `Qwen 3.5` now supports `--pack`, `--target-tokens-per-step`, `--dpo` (reusing one frozen base), `--diloco` (via the shared `TrainableParamStore` trait), and `--resume` (`qwen35_checkpoint.json` and `qwen35_checkpoint.bin` storing LoRA weights, AdamW moments, and step).

### Qwen 3.5 MoE inference (`qwen3_5_moe` / `qwen35moe`)

`swage plan`, `generate`, `chat`, and `serve` run `Qwen 3.5` MoE checkpoints (`Qwen3.5-35B-A3B`, `Qwen3.6-35B-A3B`) on a single 12 GB GPU. The dense backbone and shared expert stay in VRAM. Routed experts stay in pinned host RAM (`NF4-64` Marlin format) with an auto-sized VRAM hot-expert LRU cache.

- Native ABI symbols: `qwen35_create_v3`, `qwen35_load_expert_tensor`, `qwen35_load_expert_batch`, and `qwen35_moe_cache_stats`.
- Upload pipeline: the loader dequantizes up to `32` GGUF expert slices in parallel into one reusable buffer. It packs and repacks each batch with one GPU sync, then frees staging buffers before inference.
- Runtime pipeline: `run_moe_mlp_block` uses CUDA event overlap between router top-k readback, shared expert compute, and early PCIe prefetch. Prefill uses dynamic `prefill_chunk = 512` and zero-allocation pinned CSR grouping.
- MoE support: `qwen3_5_moe`, `qwen3_moe`, and `gpt_oss` support inference (`--n-cpu-moe`), `train`, `grpo`, and `pack` (including QLoRA/GRPO backward).

## OpenAI-compatible HTTP server (`swage serve`)

Serve any loaded base model or PEFT adapter to agent clients over HTTP/1.1 with zero extra Rust crates or Python runtime (`rust/src/serve/http.rs`, `rust/src/serve/openai.rs`, `rust/src/serve/mod.rs`).

```sh
swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think \
  --host 127.0.0.1 --port 8080 --max-queue 8 --api-key local-key --model-name qwen3.5-4b
```

Endpoints:

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serves the embedded local web console (Chat SSE with `<think>`, read-only Runs SVG charts, and API snippets). Pass `--no-ui` to disable it. |
| `GET /ui/runs` | Lists training runs inside `--runs-dir <dir>` (requires Bearer auth when `--api-key` is set) |
| `GET /ui/runs/{id}` | Returns normalized curves and summary JSON for one run inside `--runs-dir` |
| `OPTIONS *` | Returns `204` CORS preflight headers without waiting on the GPU worker |
| `GET /health` | Returns model metadata, `kv_len`, `active_requests`, `queued_requests`, `prefix_cache_slots_used`, `prefix_cache_slots_max`, and `max_batch_size` without blocking |
| `GET /v1/models` | Lists the advertised `--model-name` (or repo ID) without blocking |
| `GET /v1/models/{id}` | Returns metadata for the loaded model (`200`) or `404` for unknown IDs |
| `POST /v1/completions` | Supports `stream: false` JSON, `stream: true` SSE with `stream_options.include_usage`, `stop`, and `cached_tokens` |
| `POST /v1/chat/completions` | Supports `stream: false` JSON, `stream: true` SSE with `stream_options.include_usage`, `response_format` (`json_object` and `json_schema`), `stop`, `<think>` `reasoning_content`, and dual `<tool_call>` parsing (`qwen35_xml` and `hermes_json`) |

Pass `--runs-dir <dir>` to browse `metrics.jsonl`, `metrics.json`, and `summary.json` read-only inside the embedded web console. Pass `--no-ui` to serve API routes only. A dedicated GPU worker thread owns the model so metadata endpoints stay responsive under active generation.

Generation requests over `--max-queue` (default `8`) receive `503 Service Unavailable`. Sockets enforce a 30-second read timeout. Set `--api-key` or `SWAGE_API_KEY` to enforce Bearer authentication on `/v1/*` and `/ui/runs*`. Consecutive turns that share a token prefix reuse the live KV cache (and Gated DeltaNet state on `Qwen 3.5`, preserving raw multi-parameter tool-call order) and report hits in `usage.prompt_tokens_details.cached_tokens`.

Key serving flags for multi-turn and concurrent workloads:

- `--prefix-cache-slots N` keeps up to `N` host-RAM KV and SSM state snapshots for prefix reuse (`0` disables, default `8`).
- `--prefix-cache-ram-mb M` caps host-RAM prefix cache usage in MiB (default `4096`, clamped to `25%` of available RAM).
- `--max-batch-size B` sets the maximum coalesced ragged micro-batch size on `Qwen 3.5` (default `4`, max `8`, `1` disables batching).
- `--batch-wait-ms MS` sets the coalescing window in milliseconds for sibling requests (default `5`).
- When `--adapter` is set, `serve` keeps `lm_head` in BF16 by default. Pass `--quantize-lm-head` to force NF4 `lm_head`, or `--no-quantize-lm-head` to keep BF16 without an adapter.

## Streaming DiLoCo over LAN or Tailscale

Connect multiple machines without NVLink or InfiniBand using `swage coordinator` (or `swage-cuda coordinator`) and `--diloco`. The coordinator runs pure CPU HTTP/1.1 with Outer Nesterov Momentum, so it can live on a laptop, Mac, or VPS. Workers and coordinators in Rust and Python share the exact same wire protocol, so you can mix them freely.

Start the coordinator:

```sh
swage coordinator --bind 0.0.0.0:7842 --workers 2 --fragments 4 \
  --outer-lr 0.7 --outer-momentum 0.9
```

Start each worker pointing at the coordinator LAN or Tailscale address (each worker automatically gets a disjoint data shard):

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/node-0 \
  --rank 16 --targets all --length 4096 --lr 0.0001 --fit \
  --diloco http://<coordinator-host>:7842 --diloco-sync-every 50 --diloco-fragments 4
```

Key flags:

| Flag | Effect |
| --- | --- |
| `--diloco-sync-every N` | Full LoRA synchronization cycle length in local optimizer steps (default `50`) |
| `--diloco-fragments P` | Split trainable LoRA weights into `P` staggered fragments (default `4`) |
| `--diloco-alpha A` | Blend weight when applying overlapped global fragment updates (default `0.5`) |
| `--diloco-quant bf16\|fp32` | Wire precision (`bf16` cuts bandwidth 2x, default `bf16`) |
| `--diloco-no-overlap` | Block steps until sync completes (useful for benchmarking) |
| `--diloco-token` / `SWAGE_DILOCO_TOKEN` | Optional shared secret header (`X-Swage-Token`) |
| `--shard-index` / `--shard-count` | Override automatic coordinator shard assignment |
| `--quorum Q` / `--staleness-decay D` | Coordinator options for synchronous quorum rounds or staleness weighting |

`--diloco` supports SFT, packed SFT, and `--dpo`. Workers must use matching model dimensions, `length`, `batch`, `rank`, `targets`, and `alpha` (verified via SHA-256 fingerprint). Combining `--diloco` with `--resume` is not supported yet.

## Chat templates (`messages` JSONL)

`swage` and `swage-cuda` format multi-turn conversations directly with `--chat-template auto|chatml|llama3|llama2|gemma|phi3|mistral|jinja|plain` (default `auto`). Auto-detection checks `tokenizer_config.json` (downloaded automatically when available), special tokens in `tokenizer.json`, and `model_type` (`qwen2` / `qwen3` -> `chatml`, Llama 3.x -> `llama3`, Gemma -> `gemma`, Phi-3 -> `phi3`, Mistral -> `mistral`, `[INST]` -> `llama2`, fallback `plain`).

For SFT, pass JSONL rows containing `messages` (only `assistant` turns and their turn-end tokens receive loss):

```jsonl
{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}
```

For DPO, pass `messages`, `chosen`, and `rejected` (or `prompt` as a message list):

```jsonl
{"messages":[{"role":"user","content":"Sky color?"}],"chosen":"Blue.","rejected":"Green."}
```

For inference, pass `--chat` and optional `--system` to wrap prompts in the detected template and stop on the turn-end token or any EOS ID (including Llama 3.x arrays such as `[128001, 128009]`):

```sh
swage generate Qwen/Qwen2.5-7B "Summarize this note." \
  --adapter runs/qwen-chat/best --chat --system "Be brief." --fit
```

### LoRA targets and scaling

Use `--targets` to choose which linear layers receive adapters. The default is `qv` (`q_proj,v_proj`) on standard Decoder models and `all` on `Qwen 3.5` (with `--alpha` equal to `--rank`).

| Preset or flag | Modules |
| --- | --- |
| `qv` (default) | `q_proj`, `v_proj` (plus `in_proj_qkv`, `out_proj` on `Qwen 3.5`) |
| `attn` | `q_proj`, `k_proj`, `v_proj`, `o_proj` (plus `in_proj_qkv`, `in_proj_z`, `out_proj` on `Qwen 3.5`) |
| `mlp` | `gate_proj`, `up_proj`, `down_proj` |
| `all` | All 7 projections (`10` including DeltaNet projections on `Qwen 3.5`) |

You can also pass a comma-separated list such as `--targets q_proj,o_proj,down_proj`. Exported adapters follow the PEFT `adapter_model.safetensors` and `adapter_config.json` layout.

### Manual memory flags

Pass these flags to either `plan` or `train` when you want exact control instead of `--fit`:

| Flag | Effect |
| --- | --- |
| `--host-checkpoints` | Shorthand for `--checkpoint-blocks --activation-storage bf16-host` |
| `--async-checkpoints` | Overlap host checkpoint transfers on a second CUDA stream |
| `--host-embeddings` | Keep untied NF4 input embeddings in system RAM |
| `--stream-embeddings` | Read BF16 input embedding rows directly from the safetensors shard |
| `--host-layers N` | Keep the first `N` frozen NF4 blocks in pinned RAM and prefetch two slots ahead |
| `--vram-gb G` / `--ram-gb G` | Override auto-detected budgets for `--fit` |
| `--checkpoint-layers N` | Checkpoint only the first `N` layers and keep activations for the rest |
| `--no-tune` | Disable automatic cuBLASLt kernel profiling when using `--fit` |
| `--pack` | Pack multiple sequences per row with block-diagonal FlashAttention and RoPE reset |
| `--target-tokens-per-step N` | Accumulate microbatches until reaching at least `N` supervised tokens per step |
| `--nf4-cache PATH` | Reuse packed NF4 projections from a private local directory |

## Pre-download a model

Use `download` to populate the local cache before going offline:

```sh
swage-cuda download Qwen/Qwen2.5-7B --revision d149729398750b98c0af14eb82c78cfe92750796
```

The downloader uses only the Python standard library. It supports HTTP `Range` resume, verifies LFS SHA-256 checksums, and ignores unrelated `.bin` weights when safetensors files exist.

## Stop and resume inside an epoch

Save progress at an optimizer step boundary and resume later with the same inputs and flags:

```sh
swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/first \
  --rank 4 --targets all --length 512 --fit \
  --accumulate-steps 4 --max-grad-norm 1 --warmup-steps 5 --decay-steps 100 \
  --checkpoint-every 10 --stop-after 10
swage-cuda train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/first \
  --rank 4 --targets all --length 512 --fit \
  --accumulate-steps 4 --max-grad-norm 1 --warmup-steps 5 --decay-steps 100 \
  --checkpoint-every 10 --resume
```

Each optimizer update weights microbatches by supervised token count, clips the global norm once, and runs AdamW. Checkpoints record the shuffled data cursor, optimizer moments, learning-rate step, and input fingerprints.

## Automatic attention selection

On Windows x64, build with `native/build.ps1 -Vendor -Arch sm_86` to enable cuDNN SDPA and CUTLASS fused attention alongside the built-in kernel. Use `--backend auto` (default) to profile and cache winners in `%LOCALAPPDATA%` (`swage/kernels`) or `$XDG_CACHE_HOME/swage/kernels`. Pass `--backend native`, `cudnn`, or `cutlass` to pin one backend.

The default workspace limit for checkpointed NF4 training is the larger of 256 MiB and the gate/up buffer. Pass `--workspace-mib` to enforce a fixed limit.

## Use your own data

Provide UTF-8 JSONL files with one object per line:

```jsonl
{"text":"Rain collected in the blue bowl."}
{"prompt":"What color was the bowl?\nAnswer:", "completion":" Blue."}
```

Text records train on next-token prediction across chunks. Prompt/completion records mask prompt and padding positions and supervise only the completion plus final EOS. Include any chat template directly in your strings.

## Run outputs

| Path | Contents |
| --- | --- |
| `metrics.json` | Epoch history with loss weighted by supervised target count |
| `last.safetensors` | Trainable tensors, AdamW moments, step, history, and input fingerprints |
| `best/` | Lowest validation loss export (PEFT adapter for LoRA, full model otherwise) |

Only optional comparison scripts and `native/check_lm_export.py` require PyTorch. See [BENCHMARKS.md](BENCHMARKS.md) to reproduce the engine comparisons and [SWAGE-BENCH.md](../SWAGE-BENCH.md) for measured results.
