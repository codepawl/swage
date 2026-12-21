"""Standalone CUDA trainer. NumPy handles host data, checkpoints and validation."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys
import threading

import numpy as np

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _library():
    directory = Path(__file__).resolve().parent
    path = directory if __package__ == "swage_cuda" else directory.parent / "build" / "native"
    if sys.platform == "win32":
        library_file = path / "swage_native.dll"
        if not library_file.is_file():
            raise OSError(
                f"Native CUDA library not found at {library_file}. "
                "Place swage_native.dll beside the package or rebuild with native/build.ps1."
            )
        cuda_root = os.environ.get("CUDA_PATH")
        if not cuda_root:
            raise OSError(
                "CUDA_PATH is not set. Install the NVIDIA CUDA Toolkit (or set CUDA_PATH) "
                "and confirm your GPU driver is up to date."
            )
        cuda = Path(cuda_root) / "bin"
        try:
            with os.add_dll_directory(str(cuda / "x64" if (cuda / "x64").exists() else cuda)):
                lib = ct.CDLL(str(library_file))
        except OSError as error:
            raise OSError(
                f"Failed to load {library_file}: {error}. "
                "Verify CUDA_PATH points to a matching CUDA Toolkit and rebuild with native/build.ps1 if needed."
            ) from error
    else:
        library_path = path / "libswage_native.so"
        try:
            lib = ct.CDLL(str(library_path))
        except OSError as initial_error:
            candidates = [
                Path(os.environ[var]) / "lib64"
                for var in ("CUDA_HOME", "CUDA_PATH")
                if os.environ.get(var)
            ]
            candidates.append(Path("/usr/local/cuda/lib64"))
            loaded = False
            for candidate in candidates:
                if not candidate.is_dir():
                    continue
                for soname in ("libcudart.so", "libcublas.so", "libcublasLt.so"):
                    shared_lib = candidate / soname
                    if shared_lib.exists():
                        ct.CDLL(str(shared_lib), mode=ct.RTLD_GLOBAL)
                try:
                    lib = ct.CDLL(str(library_path))
                    loaded = True
                    break
                except OSError:
                    continue
            if not loaded:
                raise OSError(
                    f"{initial_error}. Ensure the CUDA runtime libraries (libcudart, libcublas, libcublasLt) "
                    "are on LD_LIBRARY_PATH or set CUDA_HOME."
                ) from initial_error
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    lib.sw_create.argtypes = [ct.POINTER(p), p, i, i, i, p, i, f, f, i, i, i]
    lib.sw_epoch.argtypes = [p, p, p, i, p]
    lib.sw_read.argtypes = [p, p]
    lib.sw_close.argtypes = [p]
    lib.sw_close.restype = None
    for func in (lib.sw_create, lib.sw_epoch, lib.sw_read):
        func.restype = ct.c_char_p
    return lib


def _check(status):
    if status:
        raise RuntimeError(status.decode(errors="replace"))


def _dimensions(dims):
    dims = tuple(dims)
    if not 2 <= len(dims) <= 129 or any(type(d) is not int or not 1 <= d <= 1048576 for d in dims):
        raise ValueError("Expected positive integer widths")
    if dims[-1] < 2 or sum((a + 1) * b for a, b in zip(dims, dims[1:])) > (2**31 - 1) // 3:
        raise ValueError("Invalid classifier shape")
    return dims


def layers(dims, weights):
    """Views into the flat [W0, b0, W1, b1, ...] buffer."""
    pos = 0
    for a, b in zip(dims, dims[1:]):
        end = pos + a * b
        yield weights[pos:end].reshape(b, a), weights[end:end + b]
        pos = end + b


def initial_state(dims, seed=42):
    dims = _dimensions(dims)
    rng = np.random.default_rng(seed)
    count = sum((a + 1) * b for a, b in zip(dims, dims[1:]))
    state = np.zeros((3, count), np.float32)
    for w, b in layers(dims, state[0]):
        w[:] = rng.normal(0, np.sqrt(2 / w.shape[1]), w.shape)
    return state


def logits(dims, weights, x):
    for i, (w, b) in enumerate(layers(dims, weights)):
        if i:
            np.maximum(x, 0, out=x)
        x = x @ w.T + b
    return x


class Trainer:
    """One CUDA device per trainer. Use as a context manager on a single thread."""

    def __init__(self, dims, batch=128, lr=0.001, wd=0.01, *, state=None, step=0,
                 head_only=False, graph=True, seed=42, cache_body=False):
        self._dims = _dimensions(dims)
        count = sum((a + 1) * b for a, b in zip(self.dims, self.dims[1:]))
        if type(batch) is not int or batch <= 0 or batch * sum(self.dims) >= 2**31 - 1:
            raise ValueError("Invalid batch size")
        if type(step) is not int or not 0 <= step < 2**31 - 1 or (step and state is None):
            raise ValueError("Invalid initial step or missing state")
        if state is None:
            state = initial_state(self.dims, seed)
        state = np.require(state, dtype=np.float32, requirements=["C", "A"])
        if state.shape != (3, count) or not np.isfinite(state).all() or (state[2] < 0).any():
            raise ValueError("Expected finite weights and AdamW moments")
        self._batch, self._step, self._count = batch, step, count
        self._rows = 0
        self._losses = np.empty(batch, np.float32)
        self._owner = threading.get_ident()
        self._lib = _library()
        self._ptr = ct.c_void_p()
        shape = np.array(self.dims, np.int32)
        _check(self._lib.sw_create(ct.byref(self._ptr), shape.ctypes.data, len(shape) - 1,
                                   batch, count, state.ctypes.data, step, lr, wd, head_only, graph, cache_body))

    @property
    def dims(self):
        return self._dims

    @property
    def batch(self):
        return self._batch

    @property
    def step(self):
        return self._step

    def _handle(self):
        if not self._ptr or self._owner != threading.get_ident():
            raise RuntimeError("Trainer closed or used from another thread")
        return self._ptr

    def _prepare(self, x, y):
        x = np.require(x, dtype=np.float32, requirements=["C", "A"])
        y = np.asarray(y)
        if (x.ndim != 2 or x.shape[1] != self.dims[0] or not 0 < len(x) < 2**31
                or not np.isfinite(x).all() or y.shape != (len(x),) or y.dtype.kind not in "iu"
                or y.min() < 0 or y.max() >= self.dims[-1]):
            raise ValueError("Expected finite features and one in-range integer label per row")
        y = np.require(y, dtype=np.int32, requirements=["C", "A"])
        return x, y

    def upload(self, x, y):
        """Validate and copy a dataset once for repeated fixed-order epochs."""
        x, y = self._prepare(x, y)
        handle = self._handle()
        self._rows = 0
        _check(self._lib.sw_epoch(handle, x.ctypes.data, y.ctypes.data, len(x), None))
        self._rows = len(x)

    def train_epoch(self, x=None, y=None):
        """Pass both arrays, or neither to reuse the latest GPU dataset."""
        handle = self._handle()
        if x is None and y is None:
            if not self._rows:
                raise ValueError("Upload a dataset first")
            xp = yp = None
        else:
            x, y = self._prepare(x, y)
            xp, yp, self._rows = x.ctypes.data, y.ctypes.data, len(x)
        try:
            _check(self._lib.sw_epoch(handle, xp, yp, self._rows, self._losses.ctypes.data))
            loss = float(self._losses.sum(dtype=np.float64) / self._rows)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
        except Exception:
            self.close()
            raise
        self._step += (self._rows + self.batch - 1) // self.batch
        return loss

    def state(self):
        result = np.empty((3, self._count), np.float32)
        _check(self._lib.sw_read(self._handle(), result.ctypes.data))
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite weights or moments")
        return result

    def close(self):
        if self._ptr:
            self._lib.sw_close(self._handle())
            self._ptr = None

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, *args):
        self.close()
