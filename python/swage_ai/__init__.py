"""Zero-PyTorch, zero-nvcc Python wrapper and CLI launcher for swage."""

from .binary import binary_path, download_release, ensure_installed, resolve_binary, resolve_native_lib
from .client import Server, SwageError, doctor, download, generate, grpo, pack, plan, run, train

__version__ = "0.9.0"

__all__ = [
    "__version__",
    "Server",
    "SwageError",
    "binary_path",
    "doctor",
    "download",
    "download_release",
    "ensure_installed",
    "generate",
    "grpo",
    "pack",
    "plan",
    "resolve_binary",
    "resolve_native_lib",
    "run",
    "train",
]
