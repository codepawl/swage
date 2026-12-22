"""Estimate checkpointed NF4 LoRA allocations and auto-fit to device memory."""
import ctypes
import os
from pathlib import Path
import subprocess

if __package__:
    from .decoder import DEFAULT_LORA_TARGETS, gpu_memory_bytes, resolve_head_dim, resolve_lora_targets, shape
else:
    from decoder import DEFAULT_LORA_TARGETS, gpu_memory_bytes, resolve_head_dim, resolve_lora_targets, shape


def detect_system_memory():
    """Return (available_bytes, total_bytes) for host RAM using only stdlib, or None."""
    try:
        if os.name == "nt":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("avail_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.length = ctypes.sizeof(MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.avail_phys), int(status.total_phys)
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            values = {}
            for line in meminfo.read_text(encoding="utf8").splitlines():
                if ":" in line:
                    key, rest = line.split(":", 1)
                    parts = rest.strip().split()
                    if parts and parts[0].isdigit():
                        values[key] = int(parts[0]) * 1024
            if "MemAvailable" in values and "MemTotal" in values:
                return values["MemAvailable"], values["MemTotal"]
    except (OSError, ValueError, AttributeError):
        return None
    return None


def reconcile_gpu_memory(cuda_mem, smi_mem):
    """Combine CUDA and nvidia-smi free/total readings, preferring the lower free value when totals agree."""
    if cuda_mem is not None and smi_mem is not None:
        cuda_free, cuda_total = cuda_mem
        smi_free, smi_total = smi_mem
        max_total = max(cuda_total, smi_total)
        if max_total > 0 and abs(cuda_total - smi_total) * 20 <= max_total:
            return min(cuda_free, smi_free), cuda_total
        return cuda_free, cuda_total
    return cuda_mem if cuda_mem is not None else smi_mem


def _select_nvidia_smi_index():
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or not raw.strip():
        return 0
    first = raw.split(",", 1)[0].strip()
    if not first:
        return 0
    try:
        index = int(first)
    except ValueError:
        return None
    return index if index >= 0 else None


def nvidia_smi_gpu_memory():
    """Return (free_bytes, total_bytes) from nvidia-smi for the active GPU index, or None."""
    index = _select_nvidia_smi_index()
    if index is None:
        return None
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if index >= len(lines):
            return None
        free_mib, total_mib = (int(item.strip()) for item in lines[index].split(",", 1))
        return free_mib * (2**20), total_mib * (2**20)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def detect_gpu_memory():
    """Return (free_bytes, total_bytes) for GPU VRAM via CUDA and nvidia-smi, or None."""
    return reconcile_gpu_memory(gpu_memory_bytes(), nvidia_smi_gpu_memory())


def plan(config, batch, length, rank, *, targets=None, host_embeddings=False, host_checkpoints=False, host_layers=0,
         stream_embeddings=False, async_checkpoints=False, checkpoint_layers=None, accumulate_steps=1, dpo=False,
         reserve_mib=512):
    _, _, width, heads, kv_heads, hidden, vocab, _, layers = shape(config, batch, length, rank)
    head_dim = resolve_head_dim(config)
    q_width = heads * head_dim
    if rank <= 0 or width % 64 or q_width % 64 or head_dim not in (64, 128) or reserve_mib < 0 or accumulate_steps < 1:
        raise ValueError("Use BF16 Flash LoRA dimensions, positive rank and accumulation, and nonnegative reserve")
    if dpo and batch != 1:
        raise ValueError("--dpo requires --batch 1 (use --accumulate-steps for larger groups)")
    resolved_targets = resolve_lora_targets(targets, rank)
    host_embeddings = host_embeddings or stream_embeddings
    ckpt_layers = layers if checkpoint_layers is None else checkpoint_layers
    if type(ckpt_layers) is not int or not 0 <= ckpt_layers <= layers:
        raise ValueError("Use 0 to depth checkpoint layers")
    if host_embeddings and config["tie_word_embeddings"]:
        raise ValueError("Host embeddings require an untied head")
    if host_checkpoints and layers < 3:
        raise ValueError("Offload requires at least three blocks")
    if host_checkpoints and ckpt_layers < layers:
        raise ValueError("Host checkpoints require checkpointing all layers")
    if async_checkpoints and not host_checkpoints:
        raise ValueError("Use --host-checkpoints with --async-checkpoints")
    if type(host_layers) is not int or (host_layers and not 3 <= host_layers <= layers):
        raise ValueError("Use 3 to depth host layers, or zero to keep codes on the GPU")
    if host_layers and ckpt_layers < layers:
        raise ValueError("Host layers require checkpointing all layers")
    rows = batch * length
    kv_width = kv_heads * head_dim
    attn_width = max(width, q_width)
    projections = layers * width * (2 * q_width + 2 * kv_width + 3 * hidden)
    sizes = dict(q_proj=(q_width, width), k_proj=(kv_width, width), v_proj=(kv_width, width),
                 o_proj=(width, q_width), gate_proj=(hidden, width), up_proj=(hidden, width),
                 down_proj=(width, hidden))
    trainable = layers * rank * sum(out + inp for name, (out, inp) in sizes.items() if name in resolved_targets)
    tables = 1 if config["tie_word_embeddings"] or host_embeddings else 2
    tile = min(rows, 256) * vocab
    expansion = width * max(width, q_width, 2 * hidden)
    shared = (rows > 256 or (vocab >= width and tile % 128 == 0)) and 3 * tile <= expansion
    mlp_in_lora = "gate_proj" in resolved_targets or "up_proj" in resolved_targets
    # Approximate intermediate activations for BF16 checkpoints. Arena rounding,
    # probe allocations and the CUDA context are outside this model.
    bytes_per_trainable = 16 + (4 if accumulate_steps > 1 else 0) + (4 if dpo else 0)
    parts = dict(nf4=projections // 2 + projections // 64 * 2, tables=2 * tables * vocab * width,
                 optimizer_and_adapters=trainable * bytes_per_trainable,
                 expanded=2 * expansion, checkpoints=2 * (2 if host_checkpoints else ckpt_layers) * rows * width,
                 workspaces=rows * (8 * hidden + 28 * attn_width + 8 * rank * len(resolved_targets)),
                 output=4 * vocab + 2 * rows * attn_width if shared else 4 * tile + 2 * max(rows * attn_width, tile))
    if "o_proj" in resolved_targets:
        parts["workspaces"] += 4 * rows * q_width
    if host_embeddings:
        parts["workspaces"] -= 2 * rows * width
    if hidden >= 2 * width and not mlp_in_lora:
        parts["workspaces"] -= 4 * rows * width
    if mlp_in_lora:
        parts["workspaces"] += 4 * rows * width
    if config["model_type"] == "qwen3":
        parts["query_key_norm"] = 8 * rows * (q_width + kv_width)
    if ckpt_layers < layers:
        kept_layer_bytes = (
            rows * (4 * hidden + 12 * width + 6 * q_width + 4 * kv_width + 4 * heads + 4 * rank * len(resolved_targets))
            + (4 * rows * q_width if "o_proj" in resolved_targets else 0)
            + (4 * rows * width if mlp_in_lora else 0)
            + (4 * rows * (q_width + kv_width) if config["model_type"] == "qwen3" else 0)
        )
        parts["kept_activations"] = (layers - ckpt_layers) * kept_layer_bytes
    cache_size = parts["nf4"] + 80
    layer_bytes = projections // (2 * layers)
    if host_layers:
        parts["nf4"] -= (host_layers - 2) * layer_bytes
    pinned = 2 * (layers - 1 - int(async_checkpoints)) * rows * width if host_checkpoints else 0
    staging = 2 * min(512, rows) * width if host_embeddings else 0
    resident_host_embedding = 2 * vocab * width if host_embeddings and not stream_embeddings else 0
    pinned_host_bytes = pinned + host_layers * layer_bytes + staging
    total_host_bytes = pinned_host_bytes + resident_host_embedding
    estimated = sum(parts.values())
    label = "Q/V" if resolved_targets == DEFAULT_LORA_TARGETS else ", ".join(resolved_targets)
    dpo_suffix = ", DPO gradient buffer" if dpo else ""
    return dict(assumptions=f"NF4-64 {label} LoRA, BF16 block checkpoints, default attention workspace{dpo_suffix}",
                targets=list(resolved_targets),
                components_bytes=parts, estimated_bytes=estimated, reserve_mib=reserve_mib,
                budget_bytes=estimated + reserve_mib * 2**20,
                pinned_host_bytes=pinned_host_bytes, pinned_embedding_bytes=staging,
                pinned_checkpoint_bytes=pinned, pinned_code_bytes=host_layers * layer_bytes,
                host_embedding_bytes=staging + resident_host_embedding,
                total_host_bytes=total_host_bytes,
                embedding_file_bytes=2 * vocab * width if stream_embeddings else 0,
                cache_file_bytes=cache_size, trainable=trainable,
                excludes=["allocator rounding", "CUDA context", "kernel probes", "other applications"])


def _within_budgets(candidate, vram_bytes, ram_bytes):
    if candidate["budget_bytes"] > vram_bytes:
        return False
    if ram_bytes is not None and candidate["total_host_bytes"] > ram_bytes:
        return False
    return True


def _build_recommended(candidate, batch, length, rank, *, layers, host_embeddings, stream_embeddings,
                       host_checkpoints, async_checkpoints, host_layers, checkpoint_layers):
    return dict(
        nf4=True,
        bf16=True,
        flash=True,
        checkpoint_blocks=checkpoint_layers > 0,
        checkpoint_layers=checkpoint_layers,
        kept_layers=layers - checkpoint_layers,
        activation_storage="bf16-host" if host_checkpoints else ("bf16" if checkpoint_layers > 0 else "gpu"),
        host_checkpoints=host_checkpoints,
        async_checkpoints=async_checkpoints,
        host_embeddings=host_embeddings,
        stream_embeddings=stream_embeddings,
        host_layers=host_layers,
        targets=candidate["targets"],
        rank=rank,
        batch=batch,
        length=length,
    )


def _candidate_options(config):
    layers = config["num_hidden_layers"]
    untied = not config["tie_word_embeddings"]
    options = [(False, False, False, False, 0)]
    if untied:
        options.append((True, False, False, False, 0))
        options.append((True, True, False, False, 0))
    if layers >= 3:
        options.append((False, False, True, True, 0))
        if untied:
            options.append((True, False, True, True, 0))
            options.append((True, True, True, True, 0))
        for host_layers in range(3, layers + 1):
            if untied:
                options.append((True, False, True, True, host_layers))
                options.append((True, True, True, True, host_layers))
            else:
                options.append((False, False, True, True, host_layers))
    return options


def auto_fit(config, batch, length, rank, *, targets=None, accumulate_steps=1, dpo=False, reserve_mib=512,
             vram_bytes=None, ram_bytes=None):
    """Select the fastest NF4 offload configuration that fits VRAM and RAM budgets."""
    if vram_bytes is None:
        gpu_memory = detect_gpu_memory()
        if gpu_memory is None:
            raise RuntimeError("Could not detect GPU memory. Pass --vram-gb explicitly.")
        vram_bytes = gpu_memory[0]
    if ram_bytes is None:
        host_memory = detect_system_memory()
        ram_bytes = host_memory[0] if host_memory is not None else None
    if vram_bytes <= 0 or (ram_bytes is not None and ram_bytes <= 0):
        raise ValueError("Memory budgets must be positive")
    layers = config["num_hidden_layers"]
    options = _candidate_options(config)
    gpu_ckpt_options = [item for item in options if not item[2]]
    host_ckpt_options = [item for item in options if item[2]]
    chosen = None
    chosen_flags = None
    chosen_ckpt_layers = layers
    for flags in gpu_ckpt_options:
        host_emb, stream_emb, host_ckpt, async_ckpt, host_layers = flags
        for ckpt_layers in range(layers + 1):
            candidate = plan(
                config, batch, length, rank, targets=targets,
                host_embeddings=host_emb, stream_embeddings=stream_emb,
                host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
                host_layers=host_layers, checkpoint_layers=ckpt_layers,
                accumulate_steps=accumulate_steps, dpo=dpo, reserve_mib=reserve_mib,
            )
            if _within_budgets(candidate, vram_bytes, ram_bytes):
                if chosen is None or ckpt_layers < chosen_ckpt_layers:
                    chosen = candidate
                    chosen_flags = flags
                    chosen_ckpt_layers = ckpt_layers
                break
        if chosen is not None and chosen_ckpt_layers == 0:
            break
    if chosen is None:
        for flags in host_ckpt_options:
            host_emb, stream_emb, host_ckpt, async_ckpt, host_layers = flags
            candidate = plan(
                config, batch, length, rank, targets=targets,
                host_embeddings=host_emb, stream_embeddings=stream_emb,
                host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
                host_layers=host_layers, checkpoint_layers=layers,
                accumulate_steps=accumulate_steps, dpo=dpo, reserve_mib=reserve_mib,
            )
            if _within_budgets(candidate, vram_bytes, ram_bytes):
                chosen = candidate
                chosen_flags = flags
                chosen_ckpt_layers = layers
                break
    if chosen is not None:
        host_emb, stream_emb, host_ckpt, async_ckpt, host_layers = chosen_flags
        recommended = _build_recommended(
            chosen, batch, length, rank,
            layers=layers, host_embeddings=host_emb, stream_embeddings=stream_emb,
            host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
            host_layers=host_layers, checkpoint_layers=chosen_ckpt_layers,
        )
        return dict(chosen, fits=True, vram_budget_bytes=vram_bytes, ram_budget_bytes=ram_bytes,
                    recommended=recommended, advice=None)
    fallback_flags = options[-1]
    host_emb, stream_emb, host_ckpt, async_ckpt, host_layers = fallback_flags
    fallback = plan(
        config, batch, length, rank, targets=targets,
        host_embeddings=host_emb, stream_embeddings=stream_emb,
        host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
        host_layers=host_layers, checkpoint_layers=layers,
        accumulate_steps=accumulate_steps, dpo=dpo, reserve_mib=reserve_mib,
    )
    suggested_length = None
    probe = length // 2
    while probe >= 128:
        probe_plan = plan(
            config, batch, probe, rank, targets=targets,
            host_embeddings=host_emb, stream_embeddings=stream_emb,
            host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
            host_layers=host_layers, checkpoint_layers=layers,
            accumulate_steps=accumulate_steps, dpo=dpo, reserve_mib=reserve_mib,
        )
        if _within_budgets(probe_plan, vram_bytes, ram_bytes):
            suggested_length = probe
            break
        probe //= 2
    if suggested_length is not None:
        advice = (f"Configuration does not fit {vram_bytes / 1e9:.2f} GB VRAM. "
                  f"Try --length {suggested_length} or reduce --batch.")
    else:
        advice = (f"Configuration does not fit {vram_bytes / 1e9:.2f} GB VRAM"
                  f"{'' if ram_bytes is None else f' and {ram_bytes / 1e9:.2f} GB RAM'}. "
                  "Reduce --batch, --length, or --rank.")
    recommended = _build_recommended(
        fallback, batch, length, rank,
        layers=layers, host_embeddings=host_emb, stream_embeddings=stream_emb,
        host_checkpoints=host_ckpt, async_checkpoints=async_ckpt,
        host_layers=host_layers, checkpoint_layers=layers,
    )
    return dict(fallback, fits=False, vram_budget_bytes=vram_bytes, ram_budget_bytes=ram_bytes,
                recommended=recommended, advice=advice)
