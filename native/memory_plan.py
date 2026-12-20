"""Estimate checkpointed NF4 LoRA allocations without loading weights or CUDA."""
if __package__:
    from .decoder import shape
else:
    from decoder import shape


def plan(config, batch, length, rank, *, host_embeddings=False, host_checkpoints=False, accumulate_steps=1, reserve_mib=512):
    _, _, width, heads, kv_heads, hidden, vocab, _, layers = shape(config, batch, length, rank)
    if rank <= 0 or width % 64 or width // heads not in (64, 128) or reserve_mib < 0 or accumulate_steps < 1:
        raise ValueError("Use BF16 Flash LoRA dimensions, positive rank and accumulation, and nonnegative reserve")
    if host_embeddings and config["tie_word_embeddings"]:
        raise ValueError("Host embeddings require an untied head")
    if host_checkpoints and layers < 3:
        raise ValueError("Offload requires at least three blocks")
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
    if config["model_type"] == "qwen3":
        parts["query_key_norm"] = 8*rows*(width+kv_width)
    estimated = sum(parts.values())
    return dict(assumptions="NF4-64 Q/V LoRA, BF16 block checkpoints, default attention workspace",
                components_bytes=parts, estimated_bytes=estimated, reserve_mib=reserve_mib,
                budget_bytes=estimated + reserve_mib*2**20,
                pinned_host_bytes=2*(layers-1)*rows*width if host_checkpoints else 0,
                host_embedding_bytes=2*(vocab+rows)*width if host_embeddings else 0,
                cache_file_bytes=parts["nf4"] + 80, trainable=trainable,
                excludes=["allocator rounding", "CUDA context", "kernel probes", "other applications"])
