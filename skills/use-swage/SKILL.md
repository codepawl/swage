---
name: use-swage
description: "Run swage (zero-Python CUDA CLI) for QLoRA SFT, packing, DPO, GRPO with external verifiers, DiLoCo, DFlash/MTP speculative decode, chat, and OpenAI-compatible serving. Use for \"chạy swage\", \"train bằng swage\", \"swage grpo\", \"swage serve\". Not for PyTorch or Unsloth."
license: MIT
---

# Use swage

`swage` is a standalone Rust binary next to `swage_native.dll` (Windows) or `libswage_native.so` (Linux). It trains and serves Llama, Mistral (`--length <= sliding_window`), Qwen2, Qwen3, and `Qwen 3.5` Dense models on NVIDIA GPUs without Python or PyTorch.

## Quick workflow

1. Run `swage doctor` first. Confirm `"ok": true`, `"torch_imported": false`, and `"python_runtime": false`.
2. Run `swage plan <base> --length <N> --rank <R> --targets <preset> --fit` before training. It fetches only `config.json`.
3. Inspect the memory plan and fix any unfit budget before launching `train` or `grpo`.
4. Match `--chat-template` and `--no-think` across SFT, `train-draft`, `grpo`, `generate`, `chat`, and `serve`.
5. Smoke-test exported adapters with `swage generate <base> "<prompt>" --adapter <out>/best`.

## Pick the right command

| Goal | Command |
| --- | --- |
| Check CUDA and runtime | `swage doctor` |
| Pre-download safetensors weights | `swage download <repo-id>` |
| Pre-pack a model into NF4-64 safetensors | `swage pack <base> <out>` |
| Merge a PEFT/rsLoRA adapter into safetensors | `swage merge <base> --adapter <dir> --output <out> --dtype bf16` |
| Estimate VRAM and RAM fit | `swage plan <base> --length <N> --rank <R> --targets all --fit` |
| Run SFT, packed SFT, DPO, or DiLoCo | `swage train <base> <train.jsonl> <valid.jsonl> <out>` |
| Co-adapt a DFlash draft adapter | `swage train-draft <base> <draft> <train.jsonl> <valid.jsonl> <out>` |
| Run on-policy GRPO RL | `swage grpo <base> <train.jsonl> <out>` |
| Start a Streaming DiLoCo coordinator | `swage coordinator --bind 0.0.0.0:7842 --workers <N>` |
| Run one-shot KV-cached decode | `swage generate <base> "<prompt>"` |
| Start a multi-turn chat REPL | `swage chat <base>` |
| Start an OpenAI-compatible HTTP server | `swage serve <base> --host 127.0.0.1 --port 8080` |

## Hard rules

- Require Ampere or newer GPUs (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`). Support HuggingFace safetensors, `swage_nf4_v1` packed checkpoints, and GGUF (Llama, Qwen2, Qwen3, `Qwen 3.5` Dense/MoE inference, and Mistral with 15 GGML quant types, including split multi-part `*-00001-of-0000N.gguf` shards). Support `linear`, `llama3`, and `yarn` RoPE scaling. Reject MoE training and external AWQ/GPTQ/FP8 safetensors.
- `swage serve` exposes `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages` (`x-api-key`), OpenAI `/v1/responses`, `/tokenize`, `/detokenize`, `/metrics` (Prometheus), `min_p`, `presence_penalty`, `frequency_penalty`, `logprobs`/`top_logprobs`, `n` (`1..=16`), and `llguidance` `json_object`/`json_schema`/`regex`/`grammar` (Lark).
- `swage grpo` supports `--loss-type grpo|dr_grpo|dapo|cispo`, `--clip-eps-low`/`--clip-eps-high`, `--is-level token|sequence` (GSPO), concurrent external verifier calls, `--lr-schedule linear|cosine|wsd`, and `--rslora`.
- `swage plan` supports `Qwen 3.5` Dense (including `27B`: `Qwen3.5-27B`, `Qwen3.6-27B`, `Qwen3.8-27B`). Use `--host-layers <N>` (or auto-computed offload) on `generate`, `chat`, `serve`, and `train` to stream NF4 layers from pinned RAM.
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
