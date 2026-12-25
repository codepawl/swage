# Training, Packing, DPO, DiLoCo, and Draft LoRA

All commands below apply to `llama`, `mistral` (`--length <= sliding_window`), `qwen2`, `qwen3`, and `Qwen 3.5` Dense.

## JSONL schemas

- Plain text SFT: `{"text":"..."}`
- Prompt and completion SFT: `{"prompt":"...","completion":"..."}`
- Chat SFT (assistant-only loss masking): `{"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}`
- DPO text pairs: `{"prompt":"...","chosen":"...","rejected":"..."}`
- DPO chat pairs: `{"messages":[{"role":"user","content":"..."}],"chosen":"...","rejected":"..."}`

## LoRA targets

- `qv` (default): `q_proj`, `v_proj` (plus `in_proj_qkv`, `out_proj` on `Qwen 3.5`).
- `attn`: `q_proj`, `k_proj`, `v_proj`, `o_proj` (plus `in_proj_qkv`, `in_proj_z`, `out_proj` on `Qwen 3.5`).
- `mlp`: `gate_proj`, `up_proj`, `down_proj`.
- `all`: all `7` linear projections (`10` including DeltaNet projections on `Qwen 3.5`).
- Custom list: pass comma-separated module names such as `--targets q_proj,o_proj,down_proj`.

## Common commands

### SFT and sequence packing

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/sft \
  --rank 4 --alpha 8 --targets all --length 8192 --lr 0.0001 --fit \
  --pack --target-tokens-per-step 8192
```

Add `--no-think` for Qwen3 or `Qwen 3.5` non-thinking chat SFT. Pass `--no-tune` to skip automatic cuBLASLt profiling under `--fit`.

### Single-GPU DPO

```sh
swage train Qwen/Qwen3.5-4B data/dpo_train.jsonl data/dpo_valid.jsonl runs/dpo \
  --dpo --beta 0.1 --rank 8 --targets all --length 2048 \
  --accumulate-steps 4 --lr 0.00001 --fit
```

DPO reuses one frozen NF4 base model as the reference (zero extra base VRAM).

### Resume

Keep identical base model, dataset paths, and hyperparameters. Pass `--resume` pointing at the same output directory.

- Decoder models resume from `last.safetensors`.
- `Qwen 3.5` resumes from `qwen35_checkpoint.json` and `qwen35_checkpoint.bin` (LoRA weights, AdamW `m` and `v`, and optimizer step).

Use `--checkpoint-every <N>` and `--stop-after <N>` on decoder models for mid-epoch stops.

### Streaming DiLoCo

Start the CPU coordinator on LAN or Tailscale:

```sh
swage coordinator --bind 0.0.0.0:7842 --workers 2 --fragments 4 \
  --outer-lr 0.7 --outer-momentum 0.9
```

Point each worker at the coordinator URL (add `--diloco-token <secret>` or set `SWAGE_DILOCO_TOKEN`):

```sh
swage train Qwen/Qwen2.5-7B data/train.jsonl data/valid.jsonl runs/node-0 \
  --rank 16 --targets all --length 4096 --lr 0.0001 --fit \
  --diloco http://<coordinator-host>:7842 --diloco-sync-every 50 --diloco-fragments 4
```

Key flags: `--diloco-alpha` (default `0.5`), `--diloco-quant bf16|fp32`, `--diloco-no-overlap`, `--shard-index`, `--shard-count`, `--quorum`, `--staleness-decay`.

### DFlash LoRA co-adaptation

```sh
swage train-draft Qwen/Qwen3-8B z-lab/Qwen3-8B-DFlash-b16 data/train.jsonl data/valid.jsonl runs/draft-lora \
  --adapter runs/sft/best --rank 8 --epochs 6 --no-think
```

Match `--no-think` and `--chat-template` between target SFT and `train-draft`. Use `--draft-adapter runs/draft-lora` during `generate`, `chat`, `grpo`, or `serve` (merges on load by default).
