# Use swage with your agent

Install the `use-swage` skill so agents run `swage` cleanly with exact flags and memory checks.

- [use-swage](use-swage/SKILL.md) covers setup, memory planning, SFT, DPO, GRPO, DiLoCo, speculative generation, chat, and OpenAI-compatible serving.

## Install the skill

Copy or link `skills/use-swage` into your host's skill directory.

- Antigravity and Codex: link `skills/use-swage` into `~/.agents/skills/use-swage`.
- Hosts without skill loading: open [use-swage/SKILL.md](use-swage/SKILL.md) and its linked files as Markdown.

## What `swage` executes

`swage` runs locally on your NVIDIA GPU with zero Python or PyTorch runtime. It downloads weights only when you pass a HuggingFace repo ID to `download`, `plan`, `train`, `train-draft`, `grpo`, `generate`, `chat`, or `serve`. On first CUDA use, it can fetch missing `cublas` and `cublasLt` wheels from PyPI unless you set `SWAGE_NO_AUTO_CUDA=1` or `HF_HUB_OFFLINE=1`.
