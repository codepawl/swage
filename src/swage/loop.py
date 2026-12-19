"""Device-resident losses, sample-weighted accumulation and optional CUDA replay."""
import math
from contextlib import nullcontext

import torch


class Loop:
    """One step updates the optimizer once. The caller owns model mode and batch placement."""

    def __init__(self, loss_fn, optimizer, *, clip=None, bf16=False):
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.params = tuple(p for group in optimizer.param_groups for p in group["params"])
        if not self.params or len({p.device for p in self.params}) != 1:
            raise ValueError("Expected optimizer parameters on one device")
        if clip is not None and not (math.isfinite(clip) and clip > 0):
            raise ValueError("clip must be finite and positive")
        self.device = self.params[0].device
        self.bf16 = bf16
        self.clip = clip
        self.grad_norm = None
        self.steps = 0

    def _loss(self, batch):
        ctx = torch.autocast(self.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()
        with ctx:
            loss = self.loss_fn(batch)
        if loss.ndim:
            raise ValueError("loss_fn must return a scalar tensor")
        return loss

    def _update(self):
        if self.clip is not None:
            self.grad_norm = torch.nn.utils.clip_grad_norm_(
                self.params, self.clip, error_if_nonfinite=True)
        self.optimizer.step()

    def _compute(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(batch)
        loss.backward()
        self._update()
        return loss.detach()

    def step(self, batch):
        result = self._compute(batch)
        self.steps += 1
        return result

    def accumulate(self, batches, *, weights=None):
        """Update once from microbatch means. Pass sample or valid token counts for ragged data."""
        sizes = self._weights(batches, weights)
        value = self._accumulate(batches, sizes)
        self.steps += 1
        return value

    @staticmethod
    def _weights(batches, weights):
        if not batches:
            raise ValueError("Provide a nonempty sequence of batches")
        sizes = (1,) * len(batches) if weights is None else tuple(weights)
        if len(sizes) != len(batches) or any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("One positive integer weight per microbatch is required")
        return sizes

    def _accumulate(self, batches, sizes):
        total = sum(sizes)
        self.optimizer.zero_grad(set_to_none=True)
        value = 0
        for batch, size in zip(batches, sizes):
            part = self._loss(batch) * (size / total)
            part.backward()
            value = value + part.detach()
        self._update()
        return value


class Replay(Loop):
    """Fixed CUDA tensor tuples and constant fused AdamW only. No CPU hooks or schedules.

    Warmup consumes real updates. Capture records an update without executing it.
    Each replay then performs exactly one update. Discard after changing model state
    outside this loop, including mode, parameter storage, grads or optimizer state.
    """

    def __init__(self, loss_fn, optimizer, *, bf16=False, stream=None):
        super().__init__(loss_fn, optimizer, bf16=bf16)
        if self.device.type != "cuda" or type(optimizer) is not torch.optim.AdamW:
            raise ValueError("Replay requires CUDA AdamW")
        if not all(g["fused"] and g["capturable"] and type(g["lr"]) is float
                   for g in optimizer.param_groups):
            raise ValueError("Use fused=True, capturable=True and a constant float lr")
        self._config = self._settings()
        self._stream = torch.cuda.Stream(device=self.device) if stream is None else stream
        if self._stream.device != self.device or self._stream == torch.cuda.default_stream(self.device):
            raise ValueError("Supply a side stream on the optimizer device")
        self._graph = None
        self._static = None
        self._failed = False

    def _settings(self):
        return tuple({k: v for k, v in group.items() if k != "params"}
                     for group in self.optimizer.param_groups)

    def accumulate(self, batches, *, weights=None):
        """Capture a fixed sequence of microbatches and one fused optimizer step."""
        sizes = self._weights(batches, weights)
        return self._run(batches, sizes)

    def step(self, batch):
        return self._run((batch,), None)

    def _compute_static(self):
        if self._sizes is None:
            return self._compute(self._static[0])
        return self._accumulate(self._static, self._sizes)

    def _run(self, batches, sizes):
        if self._failed:
            raise RuntimeError("Previous graph operation failed. Restore the last checkpoint.")
        if self._settings() != self._config:
            raise ValueError("Optimizer options changed. Use Loop for dynamic schedules.")
        if any(not isinstance(batch, tuple) or not batch for batch in batches) or any(
            not isinstance(x, torch.Tensor) or x.device != self.device or x.requires_grad
            or x.layout != torch.strided for batch in batches for x in batch
        ):
            raise ValueError("Expected nonempty tuples of dense CUDA tensors without gradients")
        signature = tuple(tuple((x.shape, x.dtype) for x in batch) for batch in batches)
        if self._static is None:
            self._signature = signature
            self._sizes = sizes
            self._static = tuple(tuple(torch.empty_like(x) for x in batch) for batch in batches)
        if signature != self._signature or sizes != self._sizes:
            raise ValueError("Update type, weights, shape or dtype changed. Use Loop for dynamic batches.")
        with torch.cuda.device(self.device):
            for dest_batch, src_batch in zip(self._static, batches):
                for dest, src in zip(dest_batch, src_batch):
                    dest.copy_(src)
            self._failed = True
            if self.steps < 3:
                current = torch.cuda.current_stream()
                self._stream.wait_stream(current)
                with torch.cuda.stream(self._stream):
                    loss = self._compute_static()
                current.wait_stream(self._stream)
                loss.record_stream(current)
            else:
                if self._graph is None:
                    self._graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self._graph, stream=self._stream):
                        self._loss_buffer = self._compute_static()
                self._graph.replay()
                loss = self._loss_buffer.clone()
            self.steps += 1
            self._failed = False
            return loss
