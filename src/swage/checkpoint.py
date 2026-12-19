"""Small restart files. The caller identifies the base, data and update schedule."""
import os
from pathlib import Path
import tempfile

import torch


def atomic_save(payload, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _groups(weights, optimizer):
    by_id = {id(value): name for name, value in weights.items()}
    try:
        return [[by_id[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    except KeyError as exc:
        raise ValueError("Provide named optimizer parameters, including all groups") from exc


def save_step(path, signature, trainable, optimizer, step, stats, cuda=False):
    """Save the named parameters and buffers, optimizer and torch RNG between updates."""
    groups = _groups(trainable, optimizer)
    atomic_save(dict(version=1, signature=signature, step=step, stats=stats,
                     weights={k: v.detach().cpu() for k, v in trainable.items()},
                     groups=groups, optimizer_type=type(optimizer).__qualname__,
                     optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if cuda else None), path)


def restore_step(path, signature, trainable, optimizer, cuda=False):
    """Restore a matching run before constructing a new loop. Accept legacy v1 files."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("version") != 1 or signature != saved["signature"]:
        raise ValueError("Checkpoint config, data or model mismatch")
    weights = saved["weights"]
    if list(weights) != list(trainable) or any(
        weights[k].shape != v.shape or weights[k].dtype != v.dtype for k, v in trainable.items()
    ):
        raise ValueError("Checkpoint names, shapes or dtypes differ")
    if "groups" in saved and (saved["groups"] != _groups(trainable, optimizer)
                              or saved["optimizer_type"] != type(optimizer).__qualname__):
        raise ValueError("Checkpoint optimizer or parameter order differs")
    if cuda and saved["cuda_rng"] is None:
        raise ValueError("Checkpoint has no CUDA RNG state")
    optimizer.load_state_dict(saved["optimizer"])
    with torch.no_grad():
        for key, weight in trainable.items():
            weight.copy_(weights[key])
    torch.set_rng_state(saved["rng"])
    if cuda:
        torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved["step"], saved["stats"]
