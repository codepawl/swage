# Changelog

All notable changes to `swage` are documented here.

## v0.9.0 (2026-12-26)

### Added
- Native Qwen 3.5 MoE inference with pinned-RAM LRU expert caching and batched expert loading.
- Support for Mistral 3, Phi-3, Gemma 3/4, Qwen 3 MoE, GPT-OSS, MXFP4, CPU+GPU hybrid MoE, and MoE QLoRA/QAT.
- Split multi-part GGUF loading and Llama 3, Linear, and YaRN RoPE scaling.
- Quantized `q8_0` KV cache, paged KV radix pool, native GGML GEMV, `swage export-gguf`, and `swage merge` (accepts positional `<OUTPUT>` or `--output <DIR>`).
- Training upgrades: chunked cross-entropy, 8-bit AdamW, cosine and WSD learning-rate schedules, rsLoRA, and Dr.GRPO/DAPO/CISPO/GSPO with concurrent verifiers and `--jsonl` streaming output.
- Zero-NCCL multi-GPU planning and training (`--devices`, `--tensor-split`, `--sync-mode`), verified on `2x NVIDIA L4` with P2P parity and 1.62x to 1.84x speedup on `Qwen3.5-0.8B`.
- Serving upgrades: Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/embeddings`, `/v1/rerank`, `/metrics`, logprobs, `min_p`, Lark/regex/JSON-schema structured outputs, live per-request Multi-LoRA routing, JIT Multi-Model Router, disk prefix cache, SigLIP/Qwen3.5-VL vision prefill, and a redesigned embedded Web Console.
- Auto-fetched `cublas`/`cublasLt` runtime wheels with `SWAGE_NO_AUTO_CUDA` opt-out, plus glossary and updated docs in `README.md` and `README.vi.md`.

### Security
- Non-loopback `swage serve --host` binds now require `--api-key` (or `SWAGE_API_KEY`) unless `--allow-unauthenticated` is passed.
- Removed default wildcard CORS headers. Use `--cors-origin <ORIGIN>` to opt in.
- Non-loopback `swage coordinator --bind` now requires `--token` (or `SWAGE_DILOCO_TOKEN`) unless `--allow-unauthenticated` is passed.
- Unauthenticated `POST /shutdown` requests on the coordinator are restricted to loopback addresses (`HTTP 403`).

### Changed
- Removed legacy PyTorch `swage-train 0.3.0` from `main` so the repository stays zero-Python. It remains downloadable under the `v0.3.0` release tag.
- Cached Hugging Face repository directories auto-resolve snapshots and single `.gguf` files across CLI commands.
- `--vram-gb` and `--ram-gb` now use binary GiB (`1024^3`) and auto-enable `--fit` with a warning unless `--no-fit` is passed.
- Symmetric `--nf4` / `--no-nf4` flags across subcommands.
- `/health` now exposes `thinking_default` and sampling defaults, synced automatically by the Web Console sidebar.
- `swage serve` returns `HTTP 404` when a client requests an unknown model ID.
- Consistent `--json` output (single JSON object on stdout, JSON error on stderr) and plain error messages on stderr without `--json`.

### Fixed
- Fixed 60 dogfooding findings across SFT, DPO, GRPO, DiLoCo, GGUF export/merge, `swage serve`, CLI flags, and the Web Console.
- Fixed `grpo --optim adamw8bit` rejection and invalid `--optim` handling when `--qat` is enabled.
- Fixed Qwen 3.5 `train --optim adamw8bit --resume` crash, overwrite guard, `--stop-after`, `--checkpoint-every`, and `summary.json` epoch mean loss.
- Fixed Decoder TensorBoard/W&B `train/loss` telemetry key mismatch.
- Fixed DiLoCo internal multi-GPU options forwarding and worker output shard isolation.
- Fixed upfront SSE sampling validation, HTTP/1.1 `Transfer-Encoding: chunked` body decoding, URL percent-decoding on `/v1/models/{id}` and `/ui/runs/{id}`, `/v1/responses` incomplete truncation status, and `/v1/messages` error envelopes.
- Fixed Web Console `chunk.error` handling, safe Retry turn truncation, API snippet auth escaping, and decode-only token speed reporting.
- Added retries and running-binary checks to `scripts/install.ps1`.
- Cleaned hardcoded local paths and updated the Linux CPU-only CI `--skip` list in `.github/workflows/cuda-linux.yml`.

## v0.8.0 (2026-12-25)

- Zero-Python Rust CLI and native CUDA backend with Qwen 3.5 GGUF support, Hugging Face `org/repo:quant` pulls, prefix caching, speculative decoding, and `swage-ai` wheels.
