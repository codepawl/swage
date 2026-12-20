"""Estimate checkpointed NF4 LoRA allocations without loading weights or CUDA."""
if __package__:
    from .decoder import shape
else:
    from decoder import shape


def plan(config, batch, length, rank, *, host_embeddings=False, host_checkpoints=False, host_layers=0,
         stream_embeddings=False,
         async_checkpoints=False, accumulate_steps=1, reserve_mib=512):
    _, _, width, heads, kv_heads, hidden, vocab, _, layers = shape(config, batch, length, rank)
    if rank <= 0 or width % 64 or width // heads not in (64, 128) or reserve_mib < 0 or accumulate_steps < 1:
        raise ValueError("Use BF16 Flash LoRA dimensions, positive rank and accumulation, and nonnegative reserve")
    host_embeddings = host_embeddings or stream_embeddings
    if host_embeddings and config["tie_word_embeddings"]:
        raise ValueError("Host embeddings require an untied head")
    if host_checkpoints and layers < 3:
        raise ValueError("Offload requires at least three blocks")
    if async_checkpoints and not host_checkpoints:
        raise ValueError("Use --host-checkpoints with --async-checkpoints")
    if type(host_layers) is not int or (host_layers and not 3 <= host_layers <= layers):
        raise ValueError("Use 3 to depth host layers, or zero to keep codes on the GPU")
    rows = batch * length
    kv_width = kv_heads * (width // heads)
    projections = layers * width * (2*width + 2*kv_width + 3*hidden)
    trainable = layers * rank * (3*width + kv_width)
    tables = 1 if config["tie_word_embeddings"] or host_embeddings else 2
    tile = min(rows, 256) * vocab
    expansion = width * max(width, 2*hidden)
    shared = (rows > 256 or (vocab >= width and tile % 128 == 0)) and 3*tile <= expansion
    # Approximate intermediate activations for BF16 checkpoints. Arena rounding,
    # probe allocations and the CUDA context are outside this model.
    parts = dict(nf4=projections//2 + projections//64*2, tables=2*tables*vocab*width,
                 optimizer_and_adapters=trainable*(20 if accumulate_steps > 1 else 16),
                 expanded=2*expansion, checkpoints=2*(2 if host_checkpoints else layers)*rows*width,
                 workspaces=rows*(8*hidden + 28*width),
                 output=4*vocab+2*rows*width if shared else 4*tile+2*max(rows*width, tile))
    if host_embeddings:
        parts["workspaces"] -= 2*rows*width
    if hidden >= 2*width:
        parts["workspaces"] -= 4*rows*width
    if config["model_type"] == "qwen3":
        parts["query_key_norm"] = 8*rows*(width+kv_width)
    cache_size = parts["nf4"] + 80
    layer_bytes = projections // (2*layers)
    if host_layers:
        parts["nf4"] -= (host_layers-2) * layer_bytes
    pinned = 2*(layers-1-int(async_checkpoints))*rows*width if host_checkpoints else 0
    staging = 2*min(512, rows)*width if host_embeddings else 0
    estimated = sum(parts.values())
    return dict(assumptions="NF4-64 Q/V LoRA, BF16 block checkpoints, default attention workspace",
                components_bytes=parts, estimated_bytes=estimated, reserve_mib=reserve_mib,
                budget_bytes=estimated + reserve_mib*2**20,
                pinned_host_bytes=pinned + host_layers*layer_bytes + staging, pinned_embedding_bytes=staging,
                pinned_checkpoint_bytes=pinned, pinned_code_bytes=host_layers*layer_bytes,
                host_embedding_bytes=staging + (2*vocab*width if host_embeddings and not stream_embeddings else 0),
                embedding_file_bytes=2*vocab*width if stream_embeddings else 0,
                cache_file_bytes=cache_size, trainable=trainable,
                excludes=["allocator rounding", "CUDA context", "kernel probes", "other applications"])
