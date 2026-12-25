# GRPO RL and External Verifiers

`swage grpo` runs PPO-clipped GRPO with Schulman KL on one GPU. It reuses the frozen NF4 base as the reference model.

## Built-in verifiers

- `math`: extracts `\boxed{...}`, `#### ...`, `Final Answer:`, `Answer:`, or the last number. Supports `--format-bonus`.
- `json`: parses fenced or raw JSON and checks `answer` equality or `required_keys`.
- `exact`: trims whitespace and compares against `answer`.
- `contains`: checks substring match against `pattern` (or `answer`).

Each JSONL row accepts `prompt` (or `messages`), plus optional `answer`, `verifier`, `required_keys`, `pattern`, and `metadata`.

## External verifiers (`cmd` and `http`)

Use `--verifier cmd --verifier-cmd "<command>"` or `--verifier http --verifier-url "<url>"`. Set `--verifier-timeout-ms <MS>` (default `10000`).

### Input JSON payload (stdin or HTTP POST body)

```json
{
  "prompt": "What is 17 * 23?",
  "completion": "391",
  "answer": "391",
  "verifier": "cmd",
  "required_keys": [],
  "pattern": null,
  "metadata": null
}
```

### Accepted output (stdout or HTTP response body)

- JSON object: `{"reward": 1.0, "passed": true}` (`score` works as an alias for `reward`, and `passed` defaults to `reward > 0.0`).
- JSON boolean: `true` or `false` (`1.0` or `0.0`).
- JSON number or plain float line: `0.75` (`passed` defaults to `reward > 0.0`).

Non-zero exit codes, HTTP errors, invalid output, or timeouts score `(0.0, false)` and log a warning to stderr. On Windows, `run_cmd_verifier` passes the command with `raw_arg` to avoid CRT quote escaping and kills the process tree with `taskkill /T /F` on timeout.

## Rollouts and resampling

- `Qwen 3.5`: batches all `group_size` rollouts in parallel with CUDA Graph replay when `2 <= group_size <= 16`. Set `SWAGE_QWEN35_NO_BATCH_ROLLOUT=1` to use sequential `mtp.*` rollouts. Pass `--draft-tokens 0` to disable MTP during eval.
- `Qwen3` / `Llama` / `Qwen2` / `Mistral`: pass `--draft-model <path-or-repo>` (and optional `--draft-adapter`) to run DFlash speculative rollouts.
- DAPO resampling: `--resample-max-tries 3` (default) draws up to three extra prompts when a group hits zero reward variance. Pass `0` to disable resampling.

## Multi-turn environment rollouts

Pass `--env-cmd "<command>"` or `--env-url "<url>"` to run multi-turn RL episodes with masked observations. Training loss applies only to model-generated tokens.

- `--env-timeout-ms <MS>`: per-step timeout in milliseconds (default `15000`).
- `--max-turns <N>`: maximum turns per rollout (default `4` when an environment is set, else `1`).
- `--max-turn-tokens <N>`: token limit per turn (default equals `--max-new-tokens`).
- Reference scripts: `examples/rlm/rlm_env_server.py` and `examples/rlm/rlm_client.py` (standard library only).

## Example commands

```sh
swage grpo Qwen/Qwen3.5-4B data/math_train.jsonl runs/grpo-qwen35 \
  --valid data/math_valid.jsonl --rank 8 --targets all --fit --chat --no-think \
  --verifier math --draft-tokens 2 --steps 10 --prompts-per-step 4 --group-size 4 --lr 0.00005

swage grpo Qwen/Qwen3.5-4B data/custom_train.jsonl runs/grpo-cmd \
  --fit --chat --no-think --rank 4 --steps 4 --group-size 4 \
  --verifier cmd --verifier-cmd "uv run --no-project python score.py" --verifier-timeout-ms 15000
```

## Outputs

- `best/`: best held-out PEFT adapter (`adapter_model.safetensors`, `adapter_config.json`).
- `summary.json`: `ok`, `steps`, `optimizer_steps`, `skipped_steps`, `resampled_groups`, `mean_rollout_tok_s`, `total_seconds`, `torch_imported`, `python_runtime`, and valid reward/pass-rate fields.
