---
name: use-swage
description: "Run swage (zero-Python CUDA CLI) for QLoRA SFT, packing, DPO, GRPO with external verifiers, DiLoCo, DFlash/MTP speculative decode, chat, and OpenAI-compatible serving. Use for \"chạy swage\", \"train bằng swage\", \"swage grpo\", \"swage serve\". Not for PyTorch or Unsloth."
license: MIT
---

# Use swage

`swage` is a standalone Rust binary next to `swage_native.dll` (Windows) or `libswage_native.so` (Linux). It trains and serves Llama, Mistral (`mistral3`/`ministral3`), Phi (`phi3`), Gemma (`gemma3`/`gemma4`), Qwen2, Qwen3, `Qwen 3.5` Dense/MoE, `qwen3_moe`, and `gpt_oss` models on NVIDIA GPUs without Python or PyTorch.

## Quick workflow

1. Run `swage doctor` first. Confirm `"ok": true`, `"torch_imported": false`, and `"python_runtime": false`.
2. Run `swage plan <base> --length <N> --rank <R> --targets <preset> --fit` before training. It fetches only `config.json`.
3. Inspect the memory plan and fix any unfit budget before launching `train` or `grpo`.
4. Match `--chat-template` (including `jinja` via `minijinja`) and `--no-think` across SFT, `train-draft`, `grpo`, `generate`, `chat`, and `serve`.
5. Smoke-test exported adapters with `swage generate <base> "<prompt>" --adapter <out>/best`.

## Pick the right command

| Goal | Command |
| --- | --- |
| Check CUDA and runtime | `swage doctor` |
| Pre-download safetensors weights | `swage download <repo-id>` |
| Pre-pack a model into NF4-64 safetensors | `swage pack <base> <out>` |
| Merge a PEFT/rsLoRA adapter into safetensors | `swage merge <base> --adapter <dir> --output <out> --dtype bf16` |
| Export base (or merged adapter) to GGUF | `swage export-gguf <base> <out.gguf> --quant q4_k_m` |
| Estimate VRAM and RAM fit | `swage plan <base> --length <N> --rank <R> --targets all --fit` |
| Run SFT, packed SFT, DPO, or DiLoCo | `swage train <base> <train.jsonl> <valid.jsonl> <out>` |
| Co-adapt a DFlash draft adapter | `swage train-draft <base> <draft> <train.jsonl> <valid.jsonl> <out>` |
| Run on-policy GRPO RL | `swage grpo <base> <train.jsonl> <out>` |
| Start a Streaming DiLoCo coordinator | `swage coordinator --bind 0.0.0.0:7842 --workers <N>` |
| Run one-shot KV-cached decode | `swage generate <base> "<prompt>"` |
| Start a multi-turn chat REPL | `swage chat <base>` |
| Start an OpenAI-compatible HTTP server | `swage serve <base> --host 127.0.0.1 --port 8080` |

## Hard rules

- Require Ampere or newer GPUs (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`). Turing `sm_75`, Apple Metal, and AMD ROCm are unsupported. Support HF safetensors, `swage_nf4_v1`, and GGUF (including split `*-00001-of-0000N.gguf`, native CUDA GEMV for `Q4_K`/`Q6_K`/`Q8_0`, and `MXFP4` type 39). Reject external AWQ/GPTQ/FP8 safetensors.
- `swage serve` exposes `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages` (`x-api-key`), OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/detokenize`, `/metrics`, `min_p`, `presence_penalty`, `frequency_penalty`, `logprobs`/`top_logprobs`, `n` (`1..=16`), `llguidance` `json_object`/`json_schema`/`regex`/`grammar`, `--kv-cache-quant q8_0`, `--paged-kv-pages`, `--prefill-chunk-tokens`, `--prefix-cache-dir`, and `--n-cpu-moe <N>`. CLI flags `--adapter-spec`/`--adapters-dir`, `--models-dir`/`--keep-alive`, and `--mmproj` load registries/projectors at startup (per-request HTTP swap/splice pending).
- `swage train` and `swage grpo` support MoE QLoRA/GRPO backward, `--optim adamw8bit`, `--qat none|int4|fp8`, `--loss-type grpo|dr_grpo|dapo|cispo`, `--clip-eps-low`/`--clip-eps-high`, `--is-level token|sequence`, concurrent verifiers, `--lr-schedule linear|cosine|wsd`, `--rslora`, `--tensorboard-dir`, and `--wandb-project`/`--wandb-run`.
- `swage plan` supports `Qwen 3.5` Dense (including `27B`: `Qwen3.5-27B`, `Qwen3.6-27B`, `Qwen3.8-27B`). Use `--host-layers <N>` on `generate`, `chat`, `serve`, and `train` to stream NF4 layers from pinned RAM.
- On `mistral`, keep `--length` less than or equal to `sliding_window`.
- Keep `--batch 1` with `--dpo`. Do not combine `--dpo` with `--pack` or `--target-tokens-per-step`.
- Do not combine `--target-tokens-per-step` with `--accumulate-steps` greater than `1`.
- Do not combine `--diloco` with `--resume`.
- Use `--pack` only with `--backend native` or `--backend auto` (never `cudnn` or `cutlass`).
- On `Qwen 3.5` `0.8B`, prefer FP32 when exact greedy parity with vanilla matters. BF16 verify rounding can flip close tokens.
- Keep `swage` next to `swage_native.dll` or `libswage_native.so`, or pass `--lib <path>`.
- Stop detached `swage serve` processes after automated checks. Confirm zero stray `swage` processes remain.

## Read only the matching reference

| Task | Read |
| --- | --- |
| SFT, packing, DPO, DiLoCo, resume, `train-draft`, JSONL schemas, LoRA targets | [references/training.md](references/training.md) |
| GRPO, built-in and external verifiers (`cmd` / `http`), multi-turn env rollouts, resampling | [references/grpo.md](references/grpo.md) |
| `generate`, `chat`, `serve`, endpoints, SSE, tool calls, prefix caching, micro-batching, adapter `lm_head` | [references/serving-and-inference.md](references/serving-and-inference.md) |
| CUDA auto-fetch, WDDM VRAM, manual offload flags, Windows quoting | [references/troubleshooting.md](references/troubleshooting.md) |
