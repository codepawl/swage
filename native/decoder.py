"""FP32 and mixed BF16 Llama, Qwen2 and Qwen3 training and LoRA without a tensor framework."""
from __future__ import annotations

import ctypes as ct
import json
import math
import os
from functools import lru_cache
from time import perf_counter
from pathlib import Path
import threading

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

if __package__:
    from .swage_native import _library, _check
    from .kernel_cache import KernelCache
    from .weight_source import WeightSource, weight_files
    from .packed_cache import PackedCache
else:
    from swage_native import _library, _check
    from kernel_cache import KernelCache
    from weight_source import WeightSource, weight_files
    from packed_cache import PackedCache


def resolve_head_dim(config):
    """Return explicit integer head_dim when set, else hidden_size // num_attention_heads."""
    if "head_dim" in config and config["head_dim"] is not None:
        head_dim = config["head_dim"]
        if type(head_dim) is not int or not 1 <= head_dim <= 2**20:
            raise ValueError("Invalid dimensions")
        return head_dim
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    if type(hidden) is not int or type(heads) is not int or heads < 1 or hidden % heads:
        raise ValueError("Invalid head grouping, length or tensor size")
    return hidden // heads


def shape(config, batch, length, rank):
    if (config["model_type"] not in ("llama", "qwen2", "qwen3")
            or type(config.get("tie_word_embeddings")) is not bool
            or config.get("hidden_act") != "silu" or config.get("attention_bias") or config.get("mlp_bias")
            or config.get("rope_scaling") or config.get("rope_interleaved") or config.get("attention_dropout")
            or config.get("rope_parameters") or config.get("use_sliding_window") or config.get("use_mrope")
            or (config.get("sliding_window") and config.get("use_sliding_window") is not False)
            or any(layer_type != "full_attention" for layer_type in (config.get("layer_types") or []))):
        raise ValueError("Expected Llama, Qwen2 or Qwen3 with standard RoPE, SiLU and no dropout")
    hidden_size, heads = config["hidden_size"], config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    dims = (batch, length, hidden_size, heads, kv_heads, config["intermediate_size"], config["vocab_size"],
            rank, config["num_hidden_layers"])
    if any(type(value) is not int or not (0 if index == 7 else 1) <= value <= 2**20 for index, value in enumerate(dims)):
        raise ValueError("Invalid dimensions")
    head_dim = resolve_head_dim(config)
    q_dim = heads * head_dim
    if (heads % kv_heads or head_dim % 2 or q_dim > 2**20
            or length > config["max_position_embeddings"] or batch * length > 65536
            or dims[-1] > 256 or batch * length * max(hidden_size, dims[5], rank, q_dim) >= 2**31
            or hidden_size * q_dim >= 2**31):
        raise ValueError("Invalid head grouping, length or tensor size")
    return dims


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DEFAULT_LORA_TARGETS = ("q_proj", "v_proj")
LORA_TARGET_PRESETS = {
    "qv": ("q_proj", "v_proj"),
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "all": LORA_TARGETS,
}
MLP_LORA_TARGETS = ("gate_proj", "up_proj", "down_proj")


def resolve_lora_targets(targets, rank):
    if not rank:
        if targets:
            raise ValueError("LoRA targets require a positive rank")
        return ()
    if targets is None:
        return DEFAULT_LORA_TARGETS
    if isinstance(targets, str):
        raw = targets.strip()
        if raw.lower() in LORA_TARGET_PRESETS:
            return LORA_TARGET_PRESETS[raw.lower()]
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        items = list(targets)
    if not items or any(not isinstance(item, str) or item not in LORA_TARGETS for item in items):
        allowed = ", ".join((*LORA_TARGET_PRESETS, *LORA_TARGETS))
        raise ValueError(f"Unknown LoRA target. Choose from: {allowed}")
    chosen = set(items)
    return tuple(name for name in LORA_TARGETS if name in chosen)


def lora_target_mask(targets):
    return sum(1 << LORA_TARGETS.index(name) for name in targets)


def resolve_lora_alpha(alpha, rank):
    if not rank:
        if alpha is not None:
            raise ValueError("LoRA alpha requires a positive rank")
        return 0.
    value = float(rank if alpha is None else alpha)
    if not math.isfinite(value) or value <= 0.:
        raise ValueError("LoRA alpha must be finite and positive")
    return value


def specs(dims, tied=True, qkv_bias=False, qk_norm=False, targets=DEFAULT_LORA_TARGETS, head_dim=None):
    """Parameter order matches the CUDA builder."""
    _, _, h, heads, kv, ff, vocab, rank, depth = dims
    resolved_head_dim = h // heads if head_dim is None else head_dim
    q_dim = heads * resolved_head_dim
    kv_dim = kv * resolved_head_dim
    chosen = set(targets) if rank else set()
    yield "model.embed_tokens.weight", (vocab, h)
    for i in range(depth):
        prefix = f"model.layers.{i}."
        yield prefix + "input_layernorm.weight", (h,)
        for name, out_dim, in_dim in (("q", q_dim, h), ("k", kv_dim, h), ("v", kv_dim, h), ("o", h, q_dim)):
            proj = prefix + f"self_attn.{name}_proj."
            yield proj + "weight", (out_dim, in_dim)
            if qkv_bias and name != "o":
                yield proj + "bias", (out_dim,)
            if rank and f"{name}_proj" in chosen:
                yield proj + "lora_A.weight", (rank, in_dim)
                yield proj + "lora_B.weight", (out_dim, rank)
            if qk_norm and name in ("q", "k"):
                yield prefix + f"self_attn.{name}_norm.weight", (resolved_head_dim,)
        yield prefix + "post_attention_layernorm.weight", (h,)
        for name, out, inp in (("gate", ff, h), ("up", ff, h), ("down", h, ff)):
            proj = prefix + f"mlp.{name}_proj."
            yield proj + "weight", (out, inp)
            if rank and f"{name}_proj" in chosen:
                yield proj + "lora_A.weight", (rank, inp)
                yield proj + "lora_B.weight", (out, rank)
    yield "model.norm.weight", (h,)
    if not tied:
        yield "lm_head.weight", (vocab, h)


def initial(name, size, rng, std):
    if name.endswith(".bias"):
        return np.zeros(size, dtype=np.float32)
    if len(size) == 1:
        return np.ones(size, dtype=np.float32)
    if ".lora_B." in name:
        return np.zeros(size, dtype=np.float32)
    if ".lora_A." in name:
        return rng.uniform(-1/math.sqrt(size[1]), 1/math.sqrt(size[1]), size).astype(np.float32)
    return rng.standard_normal(size, dtype=np.float32) * np.float32(std)


def read_config(folder):
    return json.loads((Path(folder) / "config.json").read_text(encoding="utf8"))


def mapped_bf16(path, shard, keys):
    """Map contiguous all-BF16 shards after safetensors has validated the file.

    Safetensors stores dense tensors in offset order without gaps. Require
    every shape and the total byte count to match before using direct views.
    Mixed types and older readers use the regular get_tensor path.
    """
    if not hasattr(shard, "offset_keys"):
        return None
    from ml_dtypes import bfloat16
    sizes = []
    for key in keys:
        view = shard.get_slice(key)
        if not hasattr(view, "get_dtype") or view.get_dtype() != "BF16":
            return None
        shape = tuple(view.get_shape())
        sizes.append((shape, math.prod(shape)))
    count = sum(n for _, n in sizes)
    with path.open("rb") as src:
        offset = 8 + int.from_bytes(src.read(8), "little")
        if not count or offset + 2*count != os.fstat(src.fileno()).st_size:
            return None
    return MappedShard(path, offset, keys, sizes, bfloat16)


class MappedShard:
    """Keep offsets, not live mappings of every page touched during loading."""

    def __init__(self, path, offset, keys, sizes, dtype):
        self.path = path
        self.dtype = dtype
        self.entries = {}
        for key, (shape, count) in zip(keys, sizes, strict=True):
            self.entries[key] = offset, shape
            offset += 2*count

    def __getitem__(self, key):
        offset, shape = self.entries[key]
        return np.memmap(self.path, mode="r", offset=offset, dtype=self.dtype, shape=shape)

    def transfer_table(self, key, shape, send, window=8*1024*1024):
        offset, actual = self.entries[key]
        if actual != tuple(shape):
            raise ValueError(f"Invalid tensor {key}")
        count = math.prod(shape)
        with self.path.open("rb") as stream:
            for start in range(0, count, window):
                size = min(count-start, window)
                view = np.memmap(stream, mode="r", offset=offset+2*start, dtype=self.dtype, shape=(size,))
                send(start, view)
                del view


BACKENDS = ("native", "cudnn", "cutlass", "auto")
ACTIVATION_STORAGE = ("gpu", "host", "bf16", "bf16-host")


@lru_cache(maxsize=1)
def _cudnn():
    """Keep the runtime and its directory alive for lazy sublibrary loads."""
    if os.name != "nt" or __package__ == "swage_cuda":
        return None
    root = Path(__file__).resolve().parents[1] / "build/vendor/cudnn/nvidia/cudnn/bin"
    if not (root / "cudnn64_9.dll").is_file():
        return None
    # Different cuDNN 9 packages use identical DLL basenames on Windows.
    # Decline a second runtime in a process already hosting one.
    lookup = ct.WinDLL("kernel32").GetModuleHandleW
    lookup.argtypes, lookup.restype = [ct.c_wchar_p], ct.c_void_p
    if lookup("cudnn64_9.dll") or lookup("cudnn_graph64_9.dll"):
        return None
    handles = []
    try:
        handles.append(os.add_dll_directory(str(root)))
        cuda = Path(os.environ["CUDA_PATH"]) / "bin"
        handles.append(os.add_dll_directory(str(cuda / "x64" if (cuda / "x64").exists() else cuda)))
        # The cuDNN dispatcher resolves sibling DLLs by basename even when
        # Python loaded it by absolute path. Pin graph before cudnnGetVersion.
        for component in ("graph", "heuristic", "engines_runtime_compiled", "engines_precompiled",
                          "engines_tensor_ir", "ops", "cnn", "adv", "ext"):
            handles.append(ct.WinDLL(str(root / f"cudnn_{component}64_9.dll")))
        return ct.WinDLL(str(root / "cudnn64_9.dll")), handles
    except OSError:
        for handle in handles:
            if hasattr(handle, "close"):
                handle.close()
        return None


def _lib():
    lib = _library()
    if not hasattr(lib, "lm_create_v7"):
        raise RuntimeError("Rebuild Swage Native with native/build.ps1")
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    if hasattr(lib, "lm_embedding_source"):
        lib.lm_embedding_source.argtypes = [p, ct.c_char_p, ct.c_int64]
        lib.lm_embedding_source.restype = ct.c_char_p
    if hasattr(lib, "lm_table_slice"):
        lib.lm_table_slice.argtypes = [p, i, p, i, i]
        lib.lm_table_slice.restype = ct.c_char_p
    lib.lm_nf4_count.argtypes = [p]
    lib.lm_nf4_count.restype = i
    lib.lm_memory.argtypes = [p, ct.POINTER(ct.c_size_t)]
    lib.lm_memory.restype = None
    lib.lm_has_vendor.argtypes = []
    lib.lm_has_vendor.restype = i
    lib.lm_create_v7.argtypes = [ct.POINTER(p), p, ct.c_size_t, i, p, f, f, f, i, i, p]
    if hasattr(lib, "lm_create_v8"):
        lib.lm_create_v8.argtypes = lib.lm_create_v7.argtypes + [i, i]
        lib.lm_create_v8.restype = ct.c_char_p
    if hasattr(lib, "lm_create_v9"):
        lib.lm_create_v9.argtypes = lib.lm_create_v7.argtypes + [i, i, i, f]
        lib.lm_create_v9.restype = ct.c_char_p
    if hasattr(lib, "lm_create_v10"):
        lib.lm_create_v10.argtypes = lib.lm_create_v7.argtypes + [i, i, i, f, i]
        lib.lm_create_v10.restype = ct.c_char_p
    if hasattr(lib, "lm_create_v11"):
        lib.lm_create_v11.argtypes = lib.lm_create_v7.argtypes + [i, i, i, f, i, i]
        lib.lm_create_v11.restype = ct.c_char_p
    if hasattr(lib, "lm_create_v12"):
        lib.lm_create_v12.argtypes = lib.lm_create_v7.argtypes + [i, i, i, f, i, i, i]
        lib.lm_create_v12.restype = ct.c_char_p
    if hasattr(lib, "lm_create_v13"):
        lib.lm_create_v13.argtypes = lib.lm_create_v7.argtypes + [i, i, i, f, i, i, i, i]
        lib.lm_create_v13.restype = ct.c_char_p
    if hasattr(lib, "lm_set_lora_enabled"):
        lib.lm_set_lora_enabled.argtypes = [p, i]
        lib.lm_set_lora_enabled.restype = ct.c_char_p
    if hasattr(lib, "lm_decode_graph_active"):
        lib.lm_decode_graph_active.argtypes = [p]
        lib.lm_decode_graph_active.restype = i
    lib.lm_sdpa.argtypes = [p, i, ct.POINTER(i), ct.POINTER(f), ct.POINTER(f),
                           ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    lib.lm_sdpa.restype = ct.c_char_p
    if hasattr(lib, "lm_packed_v2"):
        lib.lm_packed_v2.argtypes = [p, p, ct.c_size_t, i]
        lib.lm_packed_v2.restype = ct.c_char_p
    lib.lm_tensor_v2.argtypes = [p, i, p, i, i, i]
    lib.lm_trace_step.argtypes = [p, p, p, p]
    lib.lm_trace_step.restype = ct.c_char_p
    if hasattr(lib, "lm_projection_ms"):
        lib.lm_projection_ms.argtypes = [p, p]
        lib.lm_projection_ms.restype = None
    if hasattr(lib, "lm_group_v1"):
        lib.lm_group_v1.argtypes = [p, p, i, f, f, p, p]
        lib.lm_group_v1.restype = ct.c_char_p
    if hasattr(lib, "lm_group_packed"):
        lib.lm_group_packed.argtypes = [p, p, i, f, f, p, p]
        lib.lm_group_packed.restype = ct.c_char_p
    lib.lm_batch.argtypes = [p, p, i, p, p]
    if hasattr(lib, "lm_batch_packed"):
        lib.lm_batch_packed.argtypes = [p, p, i, p, p]
        lib.lm_batch_packed.restype = ct.c_char_p
    for fn in (lib.lm_create_v7, lib.lm_tensor_v2, lib.lm_batch):
        fn.restype = ct.c_char_p
    lib.lm_profile.argtypes = [p, ct.POINTER(ct.c_double)]
    lib.lm_profile.restype = i
    lib.lm_identity.argtypes = [ct.POINTER(i)]
    lib.lm_check_base.argtypes = [p]
    lib.lm_scores.argtypes = [p, i, i, p]
    if hasattr(lib, "lm_gpu_memory"):
        lib.lm_gpu_memory.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
        lib.lm_gpu_memory.restype = ct.c_char_p
    if hasattr(lib, "lm_logits_at"):
        lib.lm_logits_at.argtypes = [p, p, i, p]
        lib.lm_logits_at.restype = ct.c_char_p
    if hasattr(lib, "lm_prefill"):
        lib.lm_prefill.argtypes = [p, p, i, p]
        lib.lm_prefill.restype = ct.c_char_p
    if hasattr(lib, "lm_decode_step"):
        lib.lm_decode_step.argtypes = [p, i, p]
        lib.lm_decode_step.restype = ct.c_char_p
    if hasattr(lib, "lm_verify_step"):
        lib.lm_verify_step.argtypes = [p, p, i, p]
        lib.lm_verify_step.restype = ct.c_char_p
    if hasattr(lib, "lm_kv_truncate"):
        lib.lm_kv_truncate.argtypes = [p, i]
        lib.lm_kv_truncate.restype = ct.c_char_p
    if hasattr(lib, "lm_kv_len"):
        lib.lm_kv_len.argtypes = [p]
        lib.lm_kv_len.restype = i
    if hasattr(lib, "lm_logprob"):
        lib.lm_logprob.argtypes = [p, p, i, ct.POINTER(ct.c_double)]
        lib.lm_logprob.restype = ct.c_char_p
    if hasattr(lib, "lm_dpo_group"):
        lib.lm_dpo_group.argtypes = [
            p, p, p, p, p,
            i, f, f, f, ct.POINTER(ct.c_double), ct.POINTER(f),
        ]
        lib.lm_dpo_group.restype = ct.c_char_p
    if hasattr(lib, "lm_trainable_slice"):
        lib.lm_trainable_slice.argtypes = [p, i, p, i, i]
        lib.lm_trainable_slice.restype = ct.c_char_p
    lib.lm_tune_v2.argtypes = [p, p, i, ct.POINTER(i), ct.POINTER(i), ct.POINTER(i)]
    for fn in (lib.lm_identity, lib.lm_tune_v2, lib.lm_check_base, lib.lm_scores):
        fn.restype = ct.c_char_p
    lib.lm_close.argtypes = [p]
    lib.lm_close.restype = None
    return lib


def gpu_memory_bytes():
    """Return (free_bytes, total_bytes) for the current CUDA device, or None if unavailable."""
    try:
        library = _lib()
        if not hasattr(library, "lm_gpu_memory"):
            return None
        free_bytes, total_bytes = ct.c_size_t(), ct.c_size_t()
        _check(library.lm_gpu_memory(ct.byref(free_bytes), ct.byref(total_bytes)))
        return int(free_bytes.value), int(total_bytes.value)
    except (OSError, RuntimeError, AttributeError):
        return None


def validate_storage(storage, bf16, flash, rank, checkpoint, depth):
    if storage not in ACTIVATION_STORAGE:
        raise ValueError("Unknown activation storage")
    if storage != "gpu" and not (bf16 and flash and rank and checkpoint):
        raise ValueError("Host or BF16 checkpoints require BF16 Flash LoRA with block checkpointing")
    if storage in ("host", "bf16-host") and depth < 3:
        raise ValueError("Offload requires at least three blocks")


def validate_gate(tile, nf4, host_embeddings, rows, width, targets=DEFAULT_LORA_TARGETS):
    if not tile:
        return
    if tile not in (64, 192) or not nf4 or host_embeddings or rows % tile or width % 32:
        raise ValueError("Experimental gate requires GPU NF4, aligned rows and FFN divisible by 32")
    if any(name in MLP_LORA_TARGETS for name in targets):
        raise ValueError("Experimental gate does not support MLP LoRA targets")
    if not hasattr(_lib(), "lm_fused_gate"):
        raise RuntimeError("Rebuild with -ExperimentalNF4 for the gate experiment")


def attention_budget(mib, dims, nf4, checkpoint):
    if mib is not None:
        if type(mib) is not int or not 0 <= mib < 2**31:
            raise ValueError("Invalid attention workspace limit")
        return mib
    if nf4 and checkpoint:
        # During SDPA the checkpointed MLP's two BF16 outputs are dead.
        batch, length, _, _, _, ff, *_ = dims
        return max(256, (batch * length * ff * 4) >> 20)
    return 256


class Decoder:
    def __init__(self, config, batch, length, *, rank=0, alpha=None, targets=None, base=None, lr=1e-4, wd=0.01,
                 graph=True, seed=42, step=0, adapter=None, bf16=False, flash=False, checkpoint_blocks=False,
                 checkpoint_layers=None, backend="auto", workspace_mib=None, activation_storage="gpu", kernel_cache=None, nf4=False,
                 host_embeddings=False, stream_embeddings=False, experimental_gate=0, nf4_cache=None, _source=None,
                 host_layers=0, async_checkpoints=False, packed=False, quantize_lm_head=False):
        if packed and backend in ("cudnn", "cutlass"):
            raise ValueError("Sequence packing requires the native or auto attention backend")
        self.packed = bool(packed)
        if nf4_cache is not None and (not nf4 or base is None):
            raise ValueError("The packed cache needs NF4 and a pretrained base")
        if backend not in BACKENDS:
            raise ValueError("Invalid attention backend or workspace limit")
        if backend in ("cudnn", "cutlass") and not (bf16 and flash):
            raise ValueError("Vendor attention requires BF16 and FlashAttention")
        mode = BACKENDS.index(backend) if bf16 and flash else 0
        self._dims = shape(config, batch, length, rank)
        self.head_dim = resolve_head_dim(config)
        q_dim = self._dims[3] * self.head_dim
        depth = self._dims[-1]
        resolved_ckpt = (depth if checkpoint_blocks else 0) if checkpoint_layers is None else checkpoint_layers
        if type(resolved_ckpt) is not int or not 0 <= resolved_ckpt <= depth:
            raise ValueError("Use 0 to depth checkpoint layers")
        if activation_storage in ("host", "bf16-host") and resolved_ckpt != depth:
            raise ValueError("Host checkpoints require checkpointing all layers")
        self.checkpoint_layers = resolved_ckpt
        checkpoint_blocks = resolved_ckpt > 0
        self.targets = resolve_lora_targets(targets, rank)
        self.alpha = resolve_lora_alpha(alpha, rank)
        target_mask = lora_target_mask(self.targets)
        lora_scale = self.alpha / rank if rank else 1.
        workspace_mib = attention_budget(workspace_mib, self._dims, nf4, checkpoint_blocks)
        validate_storage(activation_storage, bf16, flash, rank, checkpoint_blocks, self._dims[-1])
        if flash and self.head_dim not in ((64, 128) if bf16 else (64,)):
            raise ValueError("Flash attention requires head dimension 64 or BF16 with dimension 128")
        self.nf4 = bool(nf4)
        self.quantize_lm_head = bool(quantize_lm_head)
        if self.quantize_lm_head and not self.nf4:
            raise ValueError("NF4 lm_head requires --nf4")
        if nf4 and not (bf16 and flash and rank > 0 and self._dims[2] % 64 == 0 and q_dim % 64 == 0):
            raise ValueError("NF4 requires BF16 flash LoRA and a hidden size divisible by 64")
        if stream_embeddings and base is None:
            raise ValueError("Streamed embeddings require BF16 pretrained shards")
        self.stream_embeddings = stream_embeddings
        host_embeddings = host_embeddings or stream_embeddings
        if host_embeddings and (not nf4 or config["tie_word_embeddings"]):
            raise ValueError("Host embeddings require NF4 and an untied head")
        if type(host_layers) is not int or (host_layers and not (
                3 <= host_layers <= self._dims[-1] and nf4 and resolved_ckpt == depth and not experimental_gate)):
            raise ValueError("Use 3 to depth host layers with all layers checkpointed in NF4 and the standard gate")
        if async_checkpoints and activation_storage not in ("host", "bf16-host"):
            raise ValueError("Async copies require host or bf16-host checkpoints")
        quant_mode = 2 if host_embeddings else int(self.nf4)
        if stream_embeddings:
            quant_mode = 5
        validate_gate(experimental_gate, nf4, host_embeddings, batch * length, self._dims[5], self.targets)
        if experimental_gate:
            quant_mode = 4 if experimental_gate == 192 else 3
        self._compact = bool(bf16 and rank)
        self._rows = batch * length
        self._vocab = config["vocab_size"]
        head_rows = min(self._rows, 256) if self._compact else self._rows
        if (head_rows * self._vocab >= 2**31 or
                (not flash and self._rows * length * self._dims[3] >= 2**31)):
            raise ValueError("Dense tensor too large. Use BF16 LoRA with FlashAttention.")
        qkv_bias = config["model_type"] == "qwen2"
        qk_norm = config["model_type"] == "qwen3"
        self._spec = dict(specs(
            self.dims, config["tie_word_embeddings"], qkv_bias, qk_norm, self.targets, head_dim=self.head_dim
        ))
        self._index = {k: i for i, k in enumerate(self._spec)}
        self.names = tuple(k for k in self._spec if not rank or ".lora_" in k)
        self.count = sum(math.prod(self._spec[k]) for k in self.names)
        frozen = sum(map(math.prod, self._spec.values())) - self.count
        if any(math.prod(param_shape) >= 2**31 for param_shape in self._spec.values()):
            raise ValueError("Parameter tensor exceeds native limits")
        if self.count >= 2**31 or frozen >= 2**63 or type(step) is not int or not 0 <= step < 2**31:
            raise ValueError("Parameter count or step exceeds native limits")
        rope_dim = self.head_dim
        theta = config.get("rope_theta", 10000.)
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("Invalid rope_theta")
        angles = np.outer(np.arange(length), theta ** (-np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
        rope = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
        layout = np.asarray((*self.dims, int(bf16), int(flash), int(config["tie_word_embeddings"]),
                             int(checkpoint_blocks), 2 if qk_norm else int(qkv_bias), mode, workspace_mib,
                             ACTIVATION_STORAGE.index(activation_storage)), dtype=np.int32)
        self._owner = threading.get_ident()
        self._ptr, self._lib = ct.c_void_p(), _lib()
        if stream_embeddings and not hasattr(self._lib, "lm_embedding_source"):
            raise RuntimeError("Rebuild the native library for streamed embeddings")
        if qk_norm and not hasattr(self._lib, "lm_supports_qk_norm"):
            raise RuntimeError("Rebuild swage native for Qwen3 query and key normalization")
        self.step = step
        self.lr = lr
        self.last_grad_norm = None
        self._loss = np.empty(self._rows, np.float32)
        start = perf_counter()
        vendor = self._lib.lm_has_vendor()
        runtime = _cudnn() if vendor and mode in (1, 3) else None
        if not (bf16 and rank):
            kernel_cache = None
        identity = (ct.c_int * 9)()
        if kernel_cache is not None:
            _check(self._lib.lm_identity(identity))
        cache_key = layout.tolist() + [quant_mode, host_layers, int(async_checkpoints)]
        if rank and target_mask != 5:
            cache_key.append(target_mask)
        if self.packed:
            cache_key.append(1024)
        if 0 < resolved_ckpt < depth:
            cache_key.extend([2048, resolved_ckpt])
        if q_dim != self._dims[2]:
            cache_key.extend([4096, self.head_dim])
        if self.quantize_lm_head:
            cache_key.append(8192)
        self._cache = KernelCache(kernel_cache, list(identity), cache_key, graph,
                                  [vendor, runtime[0].cudnnGetVersion() if runtime else 0], self._lib._name)
        layout = np.append(layout, np.asarray([self._cache.attention, quant_mode], np.int32))
        self.projection_hits = 0
        custom_lora = bool(rank and (target_mask != 5 or lora_scale != 1.))
        create, extra = self._lib.lm_create_v7, ()
        if hasattr(self._lib, "lm_create_v13"):
            create, extra = self._lib.lm_create_v13, (
                host_layers, int(async_checkpoints), target_mask, lora_scale, int(self.packed),
                resolved_ckpt, self.head_dim, int(self.quantize_lm_head),
            )
        elif self.quantize_lm_head:
            raise RuntimeError("Rebuild the native library for NF4 lm_head")
        elif hasattr(self._lib, "lm_create_v12"):
            create, extra = self._lib.lm_create_v12, (
                host_layers, int(async_checkpoints), target_mask, lora_scale, int(self.packed),
                resolved_ckpt, self.head_dim,
            )
        elif q_dim != self._dims[2]:
            raise RuntimeError("Rebuild the native library for decoupled head_dim")
        elif hasattr(self._lib, "lm_create_v11"):
            create, extra = self._lib.lm_create_v11, (host_layers, int(async_checkpoints), target_mask, lora_scale, int(self.packed), resolved_ckpt)
        elif 0 < resolved_ckpt < depth:
            raise RuntimeError("Rebuild the native library for selective checkpointing")
        elif hasattr(self._lib, "lm_create_v10"):
            create, extra = self._lib.lm_create_v10, (host_layers, int(async_checkpoints), target_mask, lora_scale, int(self.packed))
        elif self.packed:
            raise RuntimeError("Rebuild the native library for sequence packing")
        elif hasattr(self._lib, "lm_create_v9"):
            create, extra = self._lib.lm_create_v9, (host_layers, int(async_checkpoints), target_mask, lora_scale)
        elif custom_lora:
            raise RuntimeError("Rebuild the native library for custom LoRA targets or alpha")
        elif host_layers or async_checkpoints:
            if not hasattr(self._lib, "lm_create_v8"):
                raise RuntimeError("Rebuild the native library for asynchronous transfers")
            create, extra = self._lib.lm_create_v8, (host_layers, int(async_checkpoints))
        _check(create(ct.byref(self._ptr), layout.ctypes.data, frozen, self.count,
                                   rope.ctypes.data, config["rms_norm_eps"], lr, wd, graph, step,
                                   runtime[0]._handle if runtime else None, *extra))
        try:
            if experimental_gate:
                self._lib.lm_fused_gate.argtypes = [ct.c_void_p]
                self._lib.lm_fused_gate.restype = ct.c_int
                if self._lib.lm_fused_gate(self._ptr) != experimental_gate:
                    raise RuntimeError("Experimental gate was not activated")
            self.setup_s = perf_counter() - start
            self.attention = self._selection() if bf16 and flash else None
            if self.attention is not None:
                self.attention["workspace_mib"] = workspace_mib
            fields = ("values", "recomputed", "scales", "grads", "dy16", "carry",
                      "attention_scratch", "frozen16", "pinned_host", "pair_workspace", "boundaries",
                      "nf4_codes", "nf4_absmax", "weight16")
            self.nf4_count = self._lib.lm_nf4_count(self._ptr)
            sizes = (ct.c_size_t * len(fields))()
            self._lib.lm_memory(self._ptr, sizes)
            self.buffer_bytes = dict(zip(fields, sizes))
            cache_sizes = self.buffer_bytes.copy()
            if host_layers:
                layer_bytes = self.buffer_bytes["nf4_absmax"] * 16 // self._dims[-1]
                self.buffer_bytes["pinned_codes"] = host_layers * layer_bytes
                cache_sizes["nf4_codes"] = layer_bytes * self._dims[-1]
            if host_embeddings:
                window = self._rows
                if hasattr(self._lib, "lm_embedding_window_rows"):
                    window = min(window, self._lib.lm_embedding_window_rows())
                    self.buffer_bytes["pinned_embedding_rows"] = window*self._dims[2]*2
                resident = 0 if stream_embeddings else self._vocab
                self.buffer_bytes["embedding_host"] = (resident + window)*self._dims[2]*2
            load = perf_counter()
            self._packed = None
            self.cache_read_s = self.cache_write_s = self.transfer_s = self.pack_transfer_s = 0.
            if nf4_cache is not None:
                if not hasattr(self._lib, "lm_packed_v2"):
                    raise RuntimeError("Rebuild with native/build.ps1 to use --nf4-cache")
                source = _source or WeightSource(base)
                source.verify(base)
                self._packed = PackedCache(nf4_cache, source, cache_sizes)
            self._initialize(config, base, seed, adapter)
            if self._packed:
                source.verify(base)
            self.load_s = perf_counter() - load
            self._winner = -1
            if mode == 3 and self.attention["candidates"]["cudnn"]["skipped"] != "insufficient probe memory":
                self._winner = BACKENDS.index(self.attention["selected"])
                self._cache.save(self._winner, self._cache.projections)
        except BaseException:
            self.close()
            raise

    @property
    def dims(self):
        return self._dims

    @property
    def profile(self):
        seconds = (ct.c_double * 2)()
        reused = self._lib.lm_profile(self._handle(), seconds)
        return dict(selection_s=seconds[0], capture_s=seconds[1], cache=self._cache.status,
                    attention_reused=bool(reused), projections_reused=self.projection_hits,
                    weights_s=self.load_s, nf4_cache=self._packed.status if self._packed else "disabled",
                    cache_read_s=self.cache_read_s, cache_write_s=self.cache_write_s,
                    base_transfer_s=self.transfer_s, nf4_transfer_and_pack_s=self.pack_transfer_s)

    def _selection(self):
        candidates = {}
        chosen = ct.c_int()
        for i, name in enumerate(BACKENDS[:3]):
            ms, error = ct.c_float(), ct.c_float()
            size, version = ct.c_size_t(), ct.c_size_t()
            reason = self._lib.lm_sdpa(self._handle(), i, ct.byref(chosen), ct.byref(ms),
                                       ct.byref(error), ct.byref(size), ct.byref(version))
            candidates[name] = dict(ms=ms.value or None, workspace_bytes=size.value,
                                    version=version.value or None, relative_l2=error.value if not reason else None,
                                    skipped=reason.decode("utf8", errors="replace") if reason else None)
        return dict(selected=BACKENDS[chosen.value], candidates=candidates)

    def _packed_transfer(self, data, read):
        _check(self._lib.lm_packed_v2(self._handle(), data.ctypes.data, data.nbytes, read))

    def _initialize(self, config, base, seed, adapter):
        rng = np.random.default_rng(seed)
        if base is not None:
            import ml_dtypes  # Registers BF16 for safetensors.numpy.
            if read_config(base) != config:
                raise ValueError("Base configuration mismatch")
            paths, mapping = weight_files(base)
            expected = {k for k in self._spec if ".lora_" not in k}
            # Some tied checkpoints store a second copy of the output head.
            # Verify it byte for byte before accepting a redundant tensor.
            head = "lm_head.weight"
            embedding = "model.embed_tokens.weight"
            tied_views = {}
            if config["tie_word_embeddings"]:
                if mapping is None:
                    with safe_open(paths[0], framework="numpy") as shard:
                        duplicate = head in shard.keys()
                else:
                    duplicate = head in mapping
                if duplicate:
                    expected.add(head)
            if mapping is not None and set(mapping) != expected:
                raise ValueError("Unexpected base weights or missing tensors in index")
            hit = False
            if self._packed:
                started = perf_counter()
                hit = self._packed.restore(self._packed_transfer)
                self.cache_read_s = perf_counter() - started
            for path in paths:
                keys = expected if mapping is None else {k for k in expected if mapping[k] == path.name}
                with safe_open(path, framework="numpy") as f:
                    if set(f.keys()) != keys:
                        raise ValueError("Unexpected base weights or missing tensors")
                    # Sequential reads improve readahead on large mmap shards.
                    ordered = f.offset_keys() if hasattr(f, "offset_keys") else f.keys()
                    views = mapped_bf16(path, f, ordered) if self._compact or config["model_type"] == "qwen3" else None
                    for key in ordered:
                        projection = self.nf4 and key.endswith("_proj.weight")
                        if hit and projection:
                            continue
                        if key == embedding and self.stream_embeddings:
                            if views is None:
                                raise ValueError("Streamed embeddings need an all-BF16 safetensors shard")
                            offset, _ = views.entries[key]
                            _check(self._lib.lm_embedding_source(self._handle(), str(path.resolve()).encode(), offset))
                        if (self.nf4 and views is not None and not config["tie_word_embeddings"]
                                and key in (head, embedding) and hasattr(self._lib, "lm_table_slice")):
                            started = perf_counter()
                            views.transfer_table(key, self._spec[key], lambda offset, block: _check(
                                self._lib.lm_table_slice(self._handle(), self._index[key], block.ctypes.data,
                                                         offset, block.size)))
                            self.transfer_s += perf_counter() - started
                            continue
                        value = views[key] if views is not None else f.get_tensor(key)
                        if head not in self._spec and head in expected and key in (head, embedding):
                            tied_views[key] = value
                            if key == head:
                                continue
                        started = perf_counter()
                        self._transfer(key, value, loading=True)
                        del value
                        elapsed = perf_counter() - started
                        self.transfer_s += elapsed
                        if projection:
                            self.pack_transfer_s += elapsed
                    del views
            if tied_views:
                left, right = tied_views[head], tied_views[embedding]
                if left.dtype != right.dtype or left.shape != right.shape or any(
                        not np.array_equal(left[i:i+256].view("u1"), right[i:i+256].view("u1"))
                        for i in range(0, len(left), 256)):
                    raise ValueError("Tied output head differs from input embeddings")
            if self._compact:
                _check(self._lib.lm_check_base(self._handle()))
            if self._packed and not hit:
                started = perf_counter()
                self._packed.save(self._packed_transfer)
                self.cache_write_s = perf_counter() - started
        for key, size in self._spec.items():
            if base is None or ".lora_" in key:
                self.write(key, initial(key, size, rng, config.get("initializer_range", 0.02)))
        if adapter is not None:
            if not self.dims[7] or base is None:
                raise ValueError("Adapters require a base and a positive rank")
            with safe_open(adapter, framework="numpy") as f:
                if set(f.keys()) != {"base_model.model." + k for k in self.names}:
                    raise ValueError("Unexpected adapter targets")
                for name in self.names:
                    self.write(name, f.get_tensor("base_model.model." + name))

    def _handle(self):
        if not self._ptr or self._owner != threading.get_ident():
            raise RuntimeError("Closed decoder or wrong thread")
        return self._ptr

    def _transfer(self, name, value=None, *, loading=False):
        index, size = ((name, (self.count,)) if name in (-1, -2)
                       else (self._index[name], self._spec[name]))
        dtype = np.float32
        if self._compact and len(size) == 2 and name not in self.names:
            from ml_dtypes import bfloat16
            dtype = bfloat16
        buf = (np.empty(size, dtype) if value is None
               else np.require(value, dtype=dtype, requirements=["C", "A"]))
        defer_check = loading and dtype != np.float32
        if (buf.shape != size or (value is not None and not defer_check and not np.isfinite(buf).all())
                or (name == -2 and value is not None and (buf < 0).any())):
            raise ValueError(f"Invalid tensor {name}")
        _check(self._lib.lm_tensor_v2(self._handle(), index, buf.ctypes.data, buf.size, value is None, buf.itemsize))
        if value is None and not np.isfinite(buf).all():
            raise FloatingPointError(f"Nonfinite tensor {name}")
        return buf.astype(np.float32, copy=False) if value is None else buf

    def write(self, name, value):
        self._transfer(name, value)

    def read(self, name):
        return self._transfer(name)

    def tune(self):
        """Select BF16 LoRA projection kernels before the first training step."""
        hints = self._cache.projections
        rows = np.zeros((16, 4), dtype=np.int32)
        if hints:
            rows[:len(hints)] = hints
        n, selected, hits = ct.c_int(len(hints)), ct.c_int(), ct.c_int()
        _check(self._lib.lm_tune_v2(self._handle(), rows.ctypes.data, len(rows), ct.byref(n),
                                     ct.byref(selected), ct.byref(hits)))
        self.projection_hits = hits.value
        self._cache.save(self._winner, rows[:n.value].tolist())
        return selected.value

    def _batch(self, tokens, targets):
        x, y = np.asarray(tokens), np.asarray(targets)
        if (x.shape != self.dims[:2] or y.shape != x.shape or x.dtype.kind not in "iu"
                or y.dtype.kind not in "iu" or x.min() < 0 or x.max() >= self._vocab
                or np.any((y != -100) & ((y < 0) | (y >= self._vocab)))):
            raise ValueError("Invalid token IDs, labels or batch shape")
        count = int(np.count_nonzero(y != -100))
        if not count:
            raise ValueError("Batch has no supervised tokens")
        buf = np.empty(2 * self._rows + 1, dtype=np.int32)
        buf[:self._rows], buf[self._rows:-1], buf[-1] = x.ravel(), y.ravel(), count
        return buf, count

    def _packed_batch(self, tokens, targets, positions, documents):
        base_buf, count = self._batch(tokens, targets)
        pos_arr = np.asarray(positions)
        doc_arr = np.asarray(documents)
        if (pos_arr.shape != self.dims[:2] or doc_arr.shape != self.dims[:2]
                or pos_arr.dtype.kind not in "iu" or doc_arr.dtype.kind not in "iu"):
            raise ValueError("Invalid position or document ID arrays")
        if pos_arr.min() < 0 or pos_arr.max() >= self.dims[1] or doc_arr.min() < 0:
            raise ValueError("Position or document ID out of range")
        if self.dims[1] > 1 and np.any(doc_arr[:, 1:] < doc_arr[:, :-1]):
            raise ValueError("Document IDs must be nondecreasing within each row")
        packed = np.empty(4 * self._rows + 1, dtype=np.int32)
        packed[:2 * self._rows + 1] = base_buf
        packed[2 * self._rows + 1:3 * self._rows + 1] = pos_arr.ravel()
        packed[3 * self._rows + 1:] = doc_arr.ravel()
        return packed, count

    def update(self, batches, *, lr=None, max_grad_norm=0.):
        """Take one AdamW step, weighting microbatches by their supervised token counts."""
        rate = self.lr if lr is None else lr
        if not (0 < rate <= np.finfo(np.float32).max and 0 <= max_grad_norm <= np.finfo(np.float32).max):
            raise ValueError("Use a positive learning rate and a nonnegative clipping limit")
        if self.packed:
            if not hasattr(self._lib, "lm_group_packed"):
                raise RuntimeError("Rebuild the native library for sequence packing")
            inputs = [self._packed_batch(*item) for item in batches]
            group_fn = self._lib.lm_group_packed
        else:
            if not hasattr(self._lib, "lm_group_v1"):
                raise RuntimeError("Rebuild with native/build.ps1 to use grouped updates")
            inputs = [self._batch(tokens, targets) for tokens, targets in batches]
            group_fn = self._lib.lm_group_v1
        total = sum(count for _, count in inputs)
        if not 0 < total < 2**31:
            raise ValueError("Supply between 1 and 2147483647 supervised tokens")
        packed = np.stack([data for data, _ in inputs])
        packed[:, 2 * self._rows] = total
        losses = np.empty((len(inputs), self._rows), np.float32)
        norm = ct.c_float()
        try:
            _check(group_fn(self._handle(), packed.ctypes.data, len(inputs), rate,
                            max_grad_norm, losses.ctypes.data, ct.byref(norm)))
        except RuntimeError:
            self.close()
            raise
        self.last_grad_norm = norm.value if max_grad_norm else None
        self.step += 1
        return float(losses.sum(dtype=np.float64) / total)

    def logprob(self, tokens, targets, *, use_lora=True):
        """Return exact sequence log-probability over supervised tokens (label != -100)."""
        if not hasattr(self._lib, "lm_logprob"):
            raise RuntimeError("Rebuild the native library for DPO logprob evaluation")
        if self.packed:
            raise ValueError("logprob requires unpacked sequences")
        if not use_lora and self.dims[7] <= 0:
            raise ValueError("Reference logprob toggle requires a positive LoRA rank")
        packed, count = self._batch(tokens, targets)
        if count <= 0:
            raise ValueError("logprob requires at least one supervised token")
        output = ct.c_double(0.0)
        try:
            _check(self._lib.lm_logprob(self._handle(), packed.ctypes.data, int(use_lora), ct.byref(output)))
        except RuntimeError:
            self.close()
            raise
        if not math.isfinite(output.value):
            raise FloatingPointError("Nonfinite sequence logprob")
        return float(output.value)

    def update_dpo_group(self, pairs, ref_logprobs, *, beta=0.1, lr=None, max_grad_norm=0.0):
        """Run one exact DPO optimizer step over preference pairs reusing the single base model."""
        if not hasattr(self._lib, "lm_dpo_group"):
            raise RuntimeError("Rebuild the native library for DPO training")
        if self.dims[0] != 1 or self.dims[7] <= 0 or self.packed:
            raise ValueError("DPO requires LoRA, batch=1, and unpacked sequences")
        if not pairs or len(pairs) != len(ref_logprobs):
            raise ValueError("Provide a non-empty list of preference pairs matching ref_logprobs")
        rate = self.lr if lr is None else lr
        if not (math.isfinite(beta) and beta > 0.0 and math.isfinite(rate) and rate > 0.0
                and math.isfinite(max_grad_norm) and max_grad_norm >= 0.0):
            raise ValueError("Use positive finite beta and lr, and nonnegative max_grad_norm")
        chosen_rows = []
        rejected_rows = []
        ref_chosen = np.empty(len(pairs), dtype=np.float64)
        ref_rejected = np.empty(len(pairs), dtype=np.float64)
        for index, (pair, refs) in enumerate(zip(pairs, ref_logprobs)):
            (chosen_x, chosen_y), (rejected_x, rejected_y) = pair
            chosen_buf, chosen_count = self._batch(chosen_x, chosen_y)
            rejected_buf, rejected_count = self._batch(rejected_x, rejected_y)
            if chosen_count <= 0 or rejected_count <= 0:
                raise ValueError("DPO pair has no supervised completion tokens")
            chosen_buf[2 * self._rows] = 1
            rejected_buf[2 * self._rows] = 1
            chosen_rows.append(chosen_buf)
            rejected_rows.append(rejected_buf)
            ref_w, ref_l = float(refs[0]), float(refs[1])
            if not (math.isfinite(ref_w) and math.isfinite(ref_l)):
                raise ValueError("Reference logprobs must be finite")
            ref_chosen[index] = ref_w
            ref_rejected[index] = ref_l
        chosen_data = np.stack(chosen_rows)
        rejected_data = np.stack(rejected_rows)
        metrics = (ct.c_double * 5)()
        norm = ct.c_float(0.0)
        try:
            _check(self._lib.lm_dpo_group(
                self._handle(), chosen_data.ctypes.data, rejected_data.ctypes.data,
                ref_chosen.ctypes.data, ref_rejected.ctypes.data, len(pairs),
                float(beta), float(rate), float(max_grad_norm), metrics, ct.byref(norm),
            ))
        except RuntimeError:
            self.close()
            raise
        self.last_grad_norm = norm.value if max_grad_norm else None
        self.step += 1
        return dict(
            loss=float(metrics[0]),
            chosen_reward=float(metrics[1]),
            rejected_reward=float(metrics[2]),
            margin=float(metrics[3]),
            accuracy=float(metrics[4]),
            grad_norm=self.last_grad_norm,
        )

    def read_trainable_slice(self, offset=0, count=None):
        """Copy a contiguous FP32 slice of the flat trainable vector from GPU to host."""
        if not hasattr(self._lib, "lm_trainable_slice"):
            raise RuntimeError("Rebuild the native library for Streaming DiLoCo trainable slices")
        if count is None:
            count = self.count - offset
        if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0 or offset + count > self.count:
            raise ValueError("Invalid trainable slice bounds")
        output = np.empty(count, dtype=np.float32)
        _check(self._lib.lm_trainable_slice(self._handle(), offset, output.ctypes.data, count, 1))
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite trainable weight slice")
        return output

    def write_trainable_slice(self, values, offset=0):
        """Write a contiguous finite FP32 slice into the flat trainable vector on GPU."""
        if not hasattr(self._lib, "lm_trainable_slice"):
            raise RuntimeError("Rebuild the native library for Streaming DiLoCo trainable slices")
        array = np.ascontiguousarray(values, dtype=np.float32)
        if array.ndim != 1 or array.size == 0 or type(offset) is not int or offset < 0 or offset + array.size > self.count:
            raise ValueError("Invalid trainable slice shape or bounds")
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite trainable weight slice")
        _check(self._lib.lm_trainable_slice(self._handle(), offset, array.ctypes.data, int(array.size), 0))

    def logits_at(self, tokens, position):
        """Run one forward pass and return FP32 logits for a single position."""
        if not hasattr(self._lib, "lm_logits_at"):
            raise RuntimeError("Rebuild the native library for single-position logits")
        token_array = np.asarray(tokens)
        if (token_array.shape != self.dims[:2] or token_array.dtype.kind not in "iu"
                or token_array.min() < 0 or token_array.max() >= self._vocab):
            raise ValueError("Invalid token IDs or batch shape")
        if isinstance(position, bool) or not isinstance(position, (int, np.integer)):
            raise ValueError("Position must be an integer")
        index = int(position)
        if not 0 <= index < self._rows:
            raise ValueError("Position out of range")
        packed = np.ascontiguousarray(token_array.ravel(), dtype=np.int32)
        output = np.empty(self._vocab, dtype=np.float32)
        _check(self._lib.lm_logits_at(self._handle(), packed.ctypes.data, index, output.ctypes.data))
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite logits")
        return output

    def prefill(self, tokens):
        """Populate the KV cache for a prompt (batch=1) and return last-token FP32 logits."""
        if not hasattr(self._lib, "lm_prefill"):
            raise RuntimeError("Rebuild the native library for KV-cache inference")
        if self.dims[0] != 1:
            raise ValueError("KV-cache generation requires batch=1")
        token_array = np.asarray(tokens, dtype=np.int32).ravel()
        if (token_array.size == 0 or token_array.size > self.dims[1]
                or token_array.min() < 0 or token_array.max() >= self._vocab):
            raise ValueError("Invalid prefill tokens or length")
        packed = np.ascontiguousarray(token_array, dtype=np.int32)
        output = np.empty(self._vocab, dtype=np.float32)
        _check(self._lib.lm_prefill(self._handle(), packed.ctypes.data, packed.size, output.ctypes.data))
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite logits")
        return output

    def decode_step(self, token_id):
        """Advance the KV cache by one token and return next-token FP32 logits."""
        if not hasattr(self._lib, "lm_decode_step"):
            raise RuntimeError("Rebuild the native library for KV-cache inference")
        if self.dims[0] != 1:
            raise ValueError("KV-cache generation requires batch=1")
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise ValueError("Token ID must be an integer")
        value = int(token_id)
        if not 0 <= value < self._vocab:
            raise ValueError("Token ID out of range")
        output = np.empty(self._vocab, dtype=np.float32)
        _check(self._lib.lm_decode_step(self._handle(), value, output.ctypes.data))
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite logits")
        return output

    def verify_step(self, token_ids):
        """Advance the KV cache by 1..16 tokens and return FP32 logits [count, vocab]."""
        if not hasattr(self._lib, "lm_verify_step"):
            raise RuntimeError("Rebuild the native library for speculative verify_step")
        if self.dims[0] != 1:
            raise ValueError("KV-cache generation requires batch=1")
        token_array = np.ascontiguousarray(token_ids, dtype=np.int32)
        if token_array.ndim != 1 or not 1 <= len(token_array) <= 16:
            raise ValueError("verify_step expects a 1D array of 1 to 16 token IDs")
        if (token_array < 0).any() or (token_array >= self._vocab).any():
            raise ValueError("Token ID out of range")
        count = int(len(token_array))
        output = np.empty((count, self._vocab), dtype=np.float32)
        _check(self._lib.lm_verify_step(self._handle(), token_array.ctypes.data, count, output.ctypes.data))
        if not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite logits")
        return output

    def kv_truncate(self, new_len):
        """Roll back the KV cache length to new_len in O(1)."""
        if not hasattr(self._lib, "lm_kv_truncate"):
            raise RuntimeError("Rebuild the native library for KV rollback")
        if isinstance(new_len, bool) or not isinstance(new_len, (int, np.integer)):
            raise ValueError("new_len must be an integer")
        _check(self._lib.lm_kv_truncate(self._handle(), int(new_len)))

    @property
    def kv_len(self):
        """Return the current KV-cache token length."""
        if not hasattr(self._lib, "lm_kv_len"):
            raise RuntimeError("Rebuild the native library for lm_kv_len")
        return int(self._lib.lm_kv_len(self._handle()))

    def run(self, tokens, targets, *, train=True, last_logits=False, score_slice=None, trace=False,
            positions=None, documents=None):
        """A traced update runs eagerly and returns (loss, CUDA milliseconds by category)."""
        if trace and (not train or last_logits or score_slice is not None):
            raise ValueError("Trace one training step without logits")
        if self.packed and (positions is not None or documents is not None):
            if positions is None or documents is None:
                raise ValueError("Pass both positions and documents for packed sequences")
            buf, count = self._packed_batch(tokens, targets, positions, documents)
            batch_fn = self._lib.lm_batch_packed
        elif positions is not None or documents is not None:
            raise ValueError("Enable packed=True to pass positions and documents")
        else:
            buf, count = self._batch(tokens, targets)
            batch_fn = self._lib.lm_batch
        if score_slice is not None:
            start, width = score_slice
            if (train or last_logits or type(start) is not int or type(width) is not int
                    or not 0 <= start < start+width <= self._vocab or self._rows > 256):
                raise ValueError("Logit slices require evaluation of at most 256 positions")
        last = np.empty(self._vocab, np.float32) if last_logits else None
        handle = self._handle()
        try:
            if trace:
                ms = np.empty(5, np.float32)
                _check(self._lib.lm_trace_step(handle, buf.ctypes.data, self._loss.ctypes.data, ms.ctypes.data))
            else:
                _check(batch_fn(handle, buf.ctypes.data, train, self._loss.ctypes.data,
                                last.ctypes.data if last_logits else None))
        except RuntimeError:
            self.close()
            raise
        self.step += int(train)
        loss = float(self._loss.sum(dtype=np.float64) / count)
        if not math.isfinite(loss):
            self.close()
            raise FloatingPointError("Nonfinite loss. Restore a checkpoint.")
        if trace:
            self.projection_ms = None
            if self.nf4 and hasattr(self._lib, "lm_projection_ms"):
                detail = np.empty((3, 6, 2), np.float32)
                self._lib.lm_projection_ms(handle, detail.ctypes.data)
                self.projection_ms = {
                    phase: {name: dict(expand=expand, gemm=gemm) for name, (expand, gemm) in
                            zip(("q", "k", "v", "o", "gate_up", "down"), values)}
                    for phase, values in zip(("forward", "recompute", "backward"), detail.tolist())
                }
            return loss, dict(zip(("other", "nf4_expand", "bf16_gemm", "adapter_gemm", "attention"), ms.tolist()))
        if score_slice is not None:
            scores = np.empty((self._rows, width), np.float32)
            _check(self._lib.lm_scores(handle, start, width, scores.ctypes.data))
            return loss, scores
        return (loss, last) if last_logits else loss

    def export(self, output, config, base_id):
        output = Path(output)
        rank = self.dims[7]
        if rank:
            alpha = int(self.alpha) if self.alpha.is_integer() else self.alpha
            meta = dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=base_id,
                        r=rank, lora_alpha=alpha, lora_dropout=0., bias="none",
                        target_modules=list(self.targets), inference_mode=True)
            prefix, filename, cfg = "base_model.model.", "adapter_model", "adapter_config"
        else:
            meta = dict(config, torch_dtype="float32")
            prefix, filename, cfg = "", "model", "config"
        weights = {prefix+k: self.read(k) for k in self.names}
        output.mkdir(parents=True, exist_ok=True)
        temp = output / (filename + ".tmp")
        save_file(weights, temp, metadata={"format": "pt"})
        temp.replace(output / (filename + ".safetensors"))
        tmp_config = output / (cfg + ".tmp")
        tmp_config.write_text(json.dumps(meta, indent=2), encoding="utf8")
        tmp_config.replace(output / (cfg + ".json"))

    def set_lora_enabled(self, enabled):
        """Enable or bypass LoRA branches during KV-cache inference."""
        if hasattr(self._lib, "lm_set_lora_enabled"):
            _check(self._lib.lm_set_lora_enabled(self._handle(), int(bool(enabled))))

    @property
    def decode_graph_active(self):
        """Return True once lm_decode_step has captured a CUDA Graph."""
        if hasattr(self._lib, "lm_decode_graph_active"):
            return bool(self._lib.lm_decode_graph_active(self._handle()))
        return False

    def close(self):
        if self._ptr:
            self._lib.lm_close(self._handle())
            self._ptr = None

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, *args):
        self.close()
