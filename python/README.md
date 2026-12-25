# swage-ai

Python wrapper and CLI launcher for the native Rust and CUDA `swage` binary. No PyTorch or `nvcc` install is required.

Install from GitHub:

```sh
uv pip install "git+https://github.com/codepawl/swage.git#subdirectory=python"
```

Or install a platform wheel from [GitHub Releases](https://github.com/codepawl/swage/releases) with the native binary bundled inside:

```sh
uv pip install swage_ai-0.9.0-py3-none-win_amd64.whl
```

Quick check:

```python
import swage_ai

print(swage_ai.doctor())
print(swage_ai.plan("Qwen/Qwen2.5-7B", length=8192, rank=4))

with swage_ai.Server("Qwen/Qwen3.5-4B", speculative="mtp", no_think=True, port=8080) as server:
    print(server.base_url)
```
