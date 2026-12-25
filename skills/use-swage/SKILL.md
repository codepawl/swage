---
name: use-swage
description: "Run swage (zero-Python CUDA CLI) for QLoRA SFT, packing, DPO, GRPO with external verifiers, DiLoCo, DFlash/MTP speculative decode, chat, and OpenAI-compatible serving. Use for \"chạy swage\", \"train bằng swage\", \"swage grpo\", \"swage serve\". Not for PyTorch or Unsloth."
license: MIT
---

# Use swage

`swage` is a standalone Rust binary next to `swage_native.dll` (Windows) or `libswage_native.so` (Linux). It trains and serves Llama, Mistral (`mistral3`/`ministral3`), Phi (`phi3`), Gemma (`gemma3`/`gemma4`), `gemma-embedding`, `modern-bert`/`bert`, Qwen2, Qwen3, `Qwen 3.5` Dense/MoE, `qwen3_moe`, and `gpt_oss` models on consumer NVIDIA GPUs without Python, PyTorch, or NCCL.

## Quick workflow

1. Run `swage doctor` first. Confirm `"ok": true`, `"torch_imported": false`, and `"python_runtime": false` (and inspect `"devices"`).
2. Run `swage plan <base> --length <N> --rank <R> --targets <preset> --fit` before training. Add `--devices 0,1 --tensor-split 0.5,0.5` for multi-GPU layer splits.
3. Inspect the memory plan and fix any unfit budget before launching `train` or `grpo`.
4. Match `--chat-template` (`jinja`, `chatml`, `llama3`, `gemma`, `phi3`, `mistral`, `plain`) and `--no-think` across SFT, `train-draft`, `grpo`, `generate`, `chat`, and `serve`.
5. Smoke-test exported adapters with `swage generate <base> "<prompt>" --adapter <out>/best`.

## Pick the right command

| Goal | Command |
| --- | --- |
| Check CUDA, devices, and runtime | `swage doctor` |
| Pre-download safetensors weights | `swage download <repo-id>` |
| Pre-pack a model into NF4-64 safetensors | `swage pack <base> <out>` |
| Merge a PEFT/rsLoRA adapter into safetensors | `swage merge <base> --adapter <dir> --output <out> --dtype bf16` |
| Export base (or merged adapter) to GGUF | `swage export-gguf <base> <out.gguf> --quant q4_k_m` |
| Estimate VRAM, RAM, or multi-GPU split | `swage plan <base> --length <N> --rank <R> --targets all --fit` |
| Run SFT, packed SFT, DPO, or multi-GPU | `swage train <base> <train.jsonl> <valid.jsonl> <out>` |
| Co-adapt a DFlash draft adapter | `swage train-draft <base> <draft> <train.jsonl> <valid.jsonl> <out>` |
| Run on-policy GRPO RL | `swage grpo <base> <train.jsonl> <out>` |
| Start a Streaming DiLoCo coordinator | `swage coordinator --bind 0.0.0.0:7842 --workers <N> --token <secret>` |
| Run one-shot KV-cached decode | `swage generate <base> "<prompt>"` |
| Start a multi-turn chat REPL | `swage chat <base>` |
| Start an OpenAI-compatible HTTP server | `swage serve <base> --host 127.0.0.1 --port 8080` |

## Hard rules

- Require Ampere or newer NVIDIA GPUs (`sm_80..sm_120`). Turing `sm_75`, Apple Metal, and AMD ROCm are unsupported. Pass `--device <id>` globally to pick a GPU, or `--devices 0,1 --sync-mode diloco|exact-ddp` on `swage train` for zero-NCCL multi-GPU training (verified on `2x NVIDIA L4 24 GB` `sm_89` with real P2P `peer_access`, `150/150` tests green, and `1.62x`/`1.84x` train speedup). Non-loopback `serve`/`coordinator` binds require `--api-key`/`--token` unless `--allow-unauthenticated` is passed, and CORS is opt-in via `--cors-origin`.
- Support HF safetensors, `swage_nf4_v1`, and GGUF (16 quant types including `MXFP4` type 39, split `*-00001-of-0000N.gguf`, native CUDA GEMV for `Q4_K`/`Q6_K`/`Q8_0`, and Phase 7 mappings for `phi3`/`gemma3`/`gemma4`/`mistral3`/`qwen3moe`/`gptoss`). Reject external AWQ/GPTQ/FP8 safetensors.
- `swage serve` exposes `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, `/metrics`, `min_p`, penalties, `logprobs`, `n` (`1..=16`), `llguidance` JSON/regex/Lark, `--kv-cache-quant q8_0`, `--paged-kv-pages`, `--prefill-chunk-tokens`, `--prefix-cache-dir` (`SWAGEKV1`), `--n-cpu-moe <N>`, live Multi-LoRA (`--adapter-spec`/`--adapters-dir`), JIT router (`--models-dir`/`--keep-alive`), and GPU `SigLIP`/`Qwen3.5-VL` vision (`--mmproj`).
- `swage train` and `swage grpo` support MoE QLoRA/GRPO backward, `--optim adamw8bit`, `--qat none|int4|fp8`, `--loss-type grpo|dr_grpo|dapo|cispo`, `--clip-eps-low`/`--clip-eps-high`, `--is-level token|sequence`, concurrent verifiers, `--lr-schedule linear|cosine|wsd`, `--rslora`, `--tensorboard-dir`, and `--wandb-project`/`--wandb-run`.
- `swage plan` supports `Qwen 3.5` Dense (including `27B`), auto-resolves cached HF repo dirs, uses binary GiB (`1024^3`) for `--vram-gb`/`--ram-gb`, and auto-enables `--fit` when budgets are supplied (`--no-fit` opts out). Use `--host-layers <N>` on `generate`, `chat`, `serve`, and `train` to stream NF4 layers from pinned RAM.
- Pass `--jsonl` on `swage grpo` for per-step NDJSON events; pass `--json` for single-object JSON output and JSON errors on stderr.
- On `mistral`, keep `--length <= sliding_window`. Keep `--batch 1` with `--dpo`; do not combine `--dpo` with `--pack` or `--target-tokens-per-step`.
- Do not combine `--target-tokens-per-step` with `--accumulate-steps > 1`, or `--diloco` with `--resume`. Use `--pack` only with `--backend native` or `--backend auto`.
- Stop detached `swage serve` processes after automated checks. Confirm zero stray `swage` processes remain.

## Read only the matching reference

| Task | Read |
| --- | --- |
| SFT, packing, DPO, DiLoCo, resume, `train-draft`, JSONL schemas, LoRA targets | [references/training.md](references/training.md) |
| GRPO, built-in and external verifiers (`cmd` / `http`), multi-turn env rollouts, resampling | [references/grpo.md](references/grpo.md) |
| `generate`, `chat`, `serve`, endpoints, SSE, tool calls, prefix caching, micro-batching, adapter `lm_head` | [references/serving-and-inference.md](references/serving-and-inference.md) |
| CUDA auto-fetch, WDDM VRAM, manual offload flags, Windows quoting | [references/troubleshooting.md](references/troubleshooting.md) |
