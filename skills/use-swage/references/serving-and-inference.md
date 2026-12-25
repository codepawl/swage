# Serving, Chat, and Inference

## One-shot generation (`swage generate`)

```sh
swage generate Qwen/Qwen3.5-4B "Write binary search in Python." \
  --fit --nf4 --quantize-lm-head --speculative mtp --chat --no-think --max-new-tokens 128
```

- Pass `--adapter <dir>` to load a PEFT adapter (a parent run directory resolves to `<dir>/best`).
- Pass `--speculative` with `none`, `suffix`, `draft`, `dflash`, or `mtp` (`Qwen 3.5` built-in `15`-tensor head).
- Pass `--draft-tokens K` (`1..4` for `mtp`, default `2`). Use `1..15` for `dflash` (default `7`).
- Pass `--json-object` or `--json-schema <path>` to constrain output with `llguidance` (defers enforcement until after `</think>` when thinking is active).
- Pass `--json` to suppress token streaming and print timing fields including `prefill_seconds`, `decode_seconds`, and `decode_tokens_per_second`.
- Set `SWAGE_NO_SPEC_FALLBACK=1` to disable adaptive fallback. Set `SWAGE_DFLASH_UNMERGED_LORA=1` to keep `--draft-adapter` unmerged.

## Multi-turn REPL (`swage chat`)

```sh
swage chat Qwen/Qwen3-8B --draft-model z-lab/Qwen3-8B-DFlash-b16 --no-think
swage chat Qwen/Qwen3.5-4B --speculative mtp --no-think
```

NF4 and quantized `lm_head` stay on by default (`--no-nf4`, `--no-quantize-lm-head` opt out). REPL commands are `/reset`, `/stats`, and `/quit`.

## OpenAI-compatible HTTP server (`swage serve`)

```sh
swage serve Qwen/Qwen3.5-4B --speculative mtp --no-think \
  --host 127.0.0.1 --port 8080 --max-queue 8 --api-key local-key --model-name qwen3.5-4b
```

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serves the embedded local web console (Chat SSE with `<think>`, read-only Runs SVG charts, and API snippets; pass `--no-ui` to disable) |
| `GET /ui/runs` | Lists training runs inside `--runs-dir <dir>` (requires Bearer auth when `--api-key` is set) |
| `GET /ui/runs/{id}` | Returns normalized curves and summary JSON for one run inside `--runs-dir` (rejects traversal and requires Bearer auth when set) |
| `OPTIONS *` | Returns `204` CORS preflight headers without waiting on the GPU worker |
| `GET /health` | Returns model metadata, `kv_len`, `active_requests`, `queued_requests`, `prefix_cache_slots_used`, `prefix_cache_slots_max`, and `max_batch_size` without blocking |
| `GET /v1/models` | Lists the active `--model-name` (or repo ID) without blocking |
| `GET /v1/models/{id}` | Returns `200` for the active model ID or `404` otherwise |
| `POST /v1/completions` | Supports `stream: false` JSON, `stream: true` SSE with `stream_options.include_usage`, `stop`, and `cached_tokens` |
| `POST /v1/chat/completions` | Supports `stream: false` JSON, `stream: true` SSE with `stream_options.include_usage`, `response_format` (`json_object` and `json_schema`), `stop`, `reasoning_content`, and dual `<tool_call>` parsing |

### Pre-packing and GGUF

- Run `swage pack <base> <out>` to write pre-packed NF4-64 weights (`swage_nf4_v1`) inside open `safetensors` files with `swage_quant_config.json`. One packed directory runs both QLoRA training and inference.
- Pass a local `.gguf` file or `<org>/<repo>:<quant>` as `<base>` to `download`, `plan`, `generate`, `chat`, `serve`, `train`, `grpo`, or `pack`. No external `config.json` or `tokenizer.json` is needed.
- Supported GGUF architectures are `llama`, `mistral`, `qwen2`, `qwen3`, `qwen35` (Gated DeltaNet hybrid), and `qwen35moe` (inference only in Phase 1). Supported types are `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, and `IQ4_XS`.
- Do not pass `--stream-embeddings` with a GGUF file. GGUF tensors dequantize to BF16/NF4-64 during load.
- On large `Qwen 3.5` Dense models (`27B`), `generate`, `chat`, and `serve` auto-compute `--host-layers` from free VRAM. Override with `--host-layers <N>` or `--host-embeddings`.
- On `Qwen 3.5` MoE models (`Qwen3.5-35B-A3B`, `Qwen3.6-35B-A3B`), inference keeps the backbone in VRAM. It stores routed experts in pinned host RAM and auto-sizes a VRAM hot-expert LRU cache. `swage generate --json` reports `moe_cache_hits`, `moe_cache_misses`, and `moe_cache_hit_rate`.

### Runtime details

- Pass `--runs-dir <dir>` to inspect `metrics.jsonl`, `metrics.json`, and `summary.json` read-only in the web console. Pass `--no-ui` to serve API endpoints only.
- Terminal progress uses Monochrome Telemetry (`indicatif` + `OSC 9;4`). Set `SWAGE_NO_UI=1` to disable ANSI progress or pass `--json` to `doctor`/`plan`.
- A dedicated GPU worker thread owns the model so metadata routes never block during generation.
- Generation requests past `--max-queue` (default `8`) immediately return HTTP `503 Service Unavailable`.
- Sockets enforce a 30-second read timeout.
- Set `--api-key` or `SWAGE_API_KEY` to require `Authorization: Bearer <key>` on `/v1/*` and `/ui/runs*`.
- Tool calls parse both `qwen35_xml` (`<function=...><parameter=...>`) and `hermes_json` (`{"name":...,"arguments":...}`).
- Prefix cache hits appear in `usage.prompt_tokens_details.cached_tokens`. On `Qwen 3.5`, the server preserves raw multi-parameter tool-call order across turns so Turn 2+ reuses the cached prefix.
- Host-RAM KV and SSM prefix cache: pass `--prefix-cache-slots <N>` (default `8`, `0` disables) and `--prefix-cache-ram-mb <M>` (default `4096`, clamped to `25%` of available RAM).
- Coalesced ragged micro-batching on `Qwen 3.5`: pass `--max-batch-size <B>` (default `4`, max `8`, `1` disables) and `--batch-wait-ms <MS>` (default `5`).
- Adapter `lm_head` precision: `serve` keeps `lm_head` in BF16 by default when `--adapter` is set. Pass `--quantize-lm-head` to force NF4 `lm_head`, or `--no-quantize-lm-head` to keep BF16 without an adapter.
