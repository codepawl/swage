"""Single-device training with an epoch boundary restart contract."""
from dataclasses import asdict, dataclass
from itertools import islice
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import atomic_save, restore_step, save_step
from .loop import Loop


@dataclass(frozen=True)
class Config:
    epochs: int = 5
    batch_size: int = 32
    accumulation: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.01
    clip: float | None = 1.0
    device: str = "auto"
    bf16: bool = False
    seed: int = 42
    workers: int = 0
    patience: int = 0
    schedule: str = "constant"

    def __post_init__(self):
        for key in ("epochs", "batch_size", "accumulation", "seed", "workers", "patience"):
            n = getattr(self, key)
            if type(n) is not int or n < (1 if key in ("epochs", "batch_size", "accumulation") else 0):
                raise ValueError(f"Invalid {key}")
        if not 0 < self.lr < math.inf or not 0 <= self.weight_decay < math.inf:
            raise ValueError("Invalid lr or weight_decay")
        if self.schedule not in ("constant", "cosine"):
            raise ValueError("schedule must be constant or cosine")


def resolve_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("Choose auto, cpu, cuda or mps")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("This PyTorch installation cannot access CUDA")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("This PyTorch installation cannot access MPS")
    return torch.device(device)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _move(item, device):
    if torch.is_tensor(item):
        return item.to(device, non_blocking=device.type == "cuda")
    if isinstance(item, dict):
        return {k: _move(v, device) for k, v in item.items()}
    if isinstance(item, (tuple, list)):
        return type(item)(_move(v, device) for v in item)
    return item


def _size(batch):
    first = next(iter(batch.values())) if isinstance(batch, dict) else batch[0]
    return len(first)


def _classification(model, batch):
    x, y = batch
    return torch.nn.functional.cross_entropy(model(x), y)


def _write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


class Trainer:
    """Train a module on map-style datasets. Custom losses return a scalar mean.

    weight_fn sees the CPU batch and returns the denominator of its mean loss.
    The validation metric callback returns a mapping of metric means.
    """

    def __init__(self, model, config=None, *, loss_fn=None, weight_fn=None, metrics=None,
                 collate_fn=None, optimizer_factory=None, callbacks=()):
        self.config = c = config or Config()
        self.device = resolve_device(c.device)
        if c.bf16 and (self.device.type == "mps" or
                       (self.device.type == "cuda" and not torch.cuda.is_bf16_supported())):
            raise ValueError("Use FP32 on this backend")
        self.model = model.to(self.device)
        self.loss_fn = loss_fn or _classification
        self.weight_fn = weight_fn or _size
        self.metrics = metrics
        self.collate_fn = collate_fn
        self.callbacks = tuple(callbacks)
        self.optimizer_factory = optimizer_factory

    def _loader(self, dataset, epoch=0):
        if not len(dataset):
            raise ValueError("An empty dataset cannot be trained or evaluated")
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=epoch > 0,
                          generator=torch.Generator().manual_seed(self.config.seed + epoch),
                          collate_fn=self.collate_fn, num_workers=self.config.workers,
                          pin_memory=self.device.type == "cuda")

    @torch.no_grad()
    def evaluate(self, dataset):
        training = self.model.training
        self.model.eval()
        totals = {}
        count = 0
        try:
            for batch in self._loader(dataset):
                n = self.weight_fn(batch)
                if type(n) is not int or n < 1:
                    raise ValueError("weight_fn must return a positive integer")
                batch = _move(batch, self.device)
                values = dict(self.metrics(self.model, batch)) if self.metrics else {}
                values["loss"] = self.loss_fn(self.model, batch)
                if count and values.keys() != totals.keys():
                    raise ValueError("Metric keys must be stable")
                for key, value in values.items():
                    totals[key] = totals.get(key, 0) + value * n
                count += n
            results = {k: float(v / count) for k, v in totals.items()}
            if not all(map(math.isfinite, results.values())):
                raise FloatingPointError("Nonfinite validation metric")
            return results
        finally:
            self.model.train(training)

    def _train_epoch(self, train, epoch, loop):
        self.model.train()
        batches = iter(self._loader(train, epoch))
        count = 0
        total = 0
        while window := list(islice(batches, self.config.accumulation)):
            sizes = [self.weight_fn(batch) for batch in window]
            if any(type(n) is not int or n < 1 for n in sizes):
                raise ValueError("weight_fn must return a positive integer")
            # Transfer one microbatch at a time, including a shorter final window.
            if len(window) == 1:
                loss = loop.step(window[0])
            else:
                loss = loop.accumulate(window, weights=sizes)
            count += sum(sizes)
            total = total + loss * sum(sizes)
        mean = float(total / count)
        if not math.isfinite(mean):
            raise FloatingPointError("Nonfinite training loss")
        return mean

    def fit(self, train, valid, output_dir, *, resume=False, until_epoch=None, run_id=""):
        """Save last.pt after each epoch and restore the best validation weights on return."""
        c, folder = self.config, Path(output_dir)
        end = c.epochs if until_epoch is None else until_epoch
        if type(end) is not int or not 1 <= end <= c.epochs:
            raise ValueError("until_epoch must be in the configured epoch range")
        folder.mkdir(parents=True, exist_ok=True)
        last, best = folder / "last.pt", folder / "best.pt"
        if not resume and any(folder.iterdir()):
            raise FileExistsError("Choose an empty output directory or resume the run")
        if resume and not (last.is_file() and best.is_file()):
            raise FileNotFoundError("Resume needs both last.pt and best.pt")
        if not len(train) or not len(valid):
            raise ValueError("Provide nonempty training and validation sets")
        seed_all(c.seed)
        params = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        if not params:
            raise ValueError("No trainable parameters")
        buffers = dict(self.model.named_buffers())
        state = {**params, **buffers}
        opt = (self.optimizer_factory(list(params.values())) if self.optimizer_factory else
               torch.optim.AdamW(params.values(), lr=c.lr, weight_decay=c.weight_decay,
                                 fused=self.device.type == "cuda"))
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs)
                     if c.schedule == "cosine" else None)
        loop = Loop(lambda b: self.loss_fn(self.model, _move(b, self.device)), opt,
                    clip=c.clip, bf16=c.bf16)
        signature = dict(config=asdict(c), device=self.device.type, run_id=run_id,
                         model=type(self.model).__qualname__, train=len(train), valid=len(valid))
        history, best_loss, best_epoch = [], math.inf, 0
        cuda = self.device.type == "cuda"
        if resume:
            loop.steps, stats = restore_step(last, signature, state, opt, cuda)
            history, best_loss, best_epoch = stats["history"], stats["best_loss"], stats["best_epoch"]
            if scheduler:
                scheduler.load_state_dict(stats["scheduler"])
            random.setstate(stats["python"])
            key, arr, pos, gaussian, cached = stats["numpy"]
            np.random.set_state((key, np.asarray(arr, dtype=np.uint32), pos, gaussian, cached))
            if self.device.type == "mps":
                torch.mps.set_rng_state(stats["mps"])
            if end <= len(history) or c.patience and len(history) - best_epoch >= c.patience:
                raise ValueError("No epochs remain for this run")
        else:
            _write_json(folder / "config.json", signature)
        for epoch in range(len(history) + 1, end + 1):
            started = time.monotonic()
            lr = opt.param_groups[0]["lr"]
            train_loss = self._train_epoch(train, epoch, loop)
            metrics = self.evaluate(valid)
            if scheduler:
                scheduler.step()
            record = dict(epoch=epoch, step=loop.steps, lr=lr, train_loss=train_loss,
                          validation=metrics, seconds=time.monotonic()-started)
            history.append(record)
            if metrics["loss"] < best_loss:
                best_loss, best_epoch = metrics["loss"], epoch
                atomic_save({k: v.detach().cpu() for k, v in state.items()}, best)
            stopped = bool(c.patience and epoch - best_epoch >= c.patience)
            for callback in self.callbacks:
                callback(record.copy())
            key, arr, pos, gaussian, cached = np.random.get_state()
            stats = dict(history=history, best_loss=best_loss, best_epoch=best_epoch,
                         scheduler=scheduler.state_dict() if scheduler else None,
                         python=random.getstate(), numpy=(key, arr.tolist(), pos, gaussian, cached),
                         mps=torch.mps.get_rng_state() if self.device.type == "mps" else None)
            save_step(last, signature, state, opt, loop.steps, stats, cuda)
            phase = "early_stop" if stopped else "complete" if epoch == c.epochs else "paused" if epoch == end else "running"
            result = dict(phase=phase, device=self.device.type, epochs=epoch, steps=loop.steps,
                          trainable=sum(p.numel() for p in params.values()), best_epoch=best_epoch,
                          best_loss=best_loss, history=history)
            _write_json(folder / "metrics.json", result)
            if stopped:
                break
        with torch.no_grad():
            saved = torch.load(best, map_location="cpu", weights_only=True)
            for k, v in state.items():
                v.copy_(saved[k])
        return result
