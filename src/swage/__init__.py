"""Swage. Single-device optimization for arbitrary PyTorch loss functions."""
from .trainer import Trainer, Config, seed_all
from .checkpoint import restore_step, save_step
from .loop import Loop, Replay

__all__ = ["Trainer", "Config", "seed_all", "Loop", "Replay", "restore_step", "save_step"]
__version__ = "0.3.0"
