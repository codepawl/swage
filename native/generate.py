"""Run greedy or sampled autoregressive generation with native CUDA and no PyTorch."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

if __package__:
    from .chat_template import (CHAT_TEMPLATES, detect_chat_template, encode_chat_prompt,
                                resolve_eos_tokens, turn_stop_token_id)
    from .decoder import Decoder, read_config
    from .hub import resolve_model
    from .memory_plan import auto_fit
else:
    from chat_template import (CHAT_TEMPLATES, detect_chat_template, encode_chat_prompt,
                               resolve_eos_tokens, turn_stop_token_id)
    from decoder import Decoder, read_config
    from hub import resolve_model
    from memory_plan import auto_fit


def sample_next_token(logits, *, temperature=0.0, top_k=0, top_p=1.0, rng=None):
    """Select the next token ID from 1D logits using greedy, top-k, or top-p sampling."""
    if temperature < 0 or top_k < 0 or not 0.0 < top_p <= 1.0:
        raise ValueError("Use nonnegative temperature/top_k and 0 < top_p <= 1")
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Expected finite 1D logits")
    if temperature == 0.0:
        return int(np.argmax(scores))
    scaled = scores / temperature
    indices = np.arange(scores.size)
    if 0 < top_k < scores.size:
        top_indices = np.argpartition(scaled, -top_k)[-top_k:]
        indices = top_indices
        scaled = scaled[top_indices]
    shifted = scaled - np.max(scaled)
    weights = np.exp(shifted)
    probabilities = weights / np.sum(weights)
    if top_p < 1.0:
        order = np.argsort(probabilities)[::-1]
        sorted_probs = probabilities[order]
        cumulative = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cumulative, top_p, side="left")) + 1
        cutoff = min(max(cutoff, 1), order.size)
        kept = order[:cutoff]
        indices = indices[kept]
        probabilities = probabilities[kept]
        probabilities = probabilities / np.sum(probabilities)
    generator = rng if rng is not None else np.random.default_rng()
    return int(generator.choice(indices, p=probabilities))


def load_adapter_metadata(adapter_path):
    """Return (weights_path, rank, alpha, target_modules) for a PEFT LoRA adapter."""
    target = Path(adapter_path)
    if target.is_dir():
        direct_weights = target / "adapter_model.safetensors"
        direct_config = target / "adapter_config.json"
        if direct_weights.is_file():
            config_path, weights_path = direct_config, direct_weights
        else:
            best_dir = target / "best"
            best_weights = best_dir / "adapter_model.safetensors"
            best_config = best_dir / "adapter_config.json"
            if best_weights.is_file():
                config_path, weights_path = best_config, best_weights
            else:
                raise FileNotFoundError(
                    f"Adapter weights not found: {direct_weights} or {best_weights}"
                )
    else:
        config_path = target.parent / "adapter_config.json"
        weights_path = target
    if not weights_path.is_file():
        raise FileNotFoundError(f"Adapter weights not found: {weights_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Adapter config not found: {config_path}")
    metadata = json.loads(config_path.read_text(encoding="utf8"))
    rank = metadata["r"]
    alpha = metadata.get("lora_alpha", rank)
    targets = metadata.get("target_modules", ["q_proj", "v_proj"])
    return weights_path, rank, alpha, targets


def generate_text(base, prompt, *, adapter=None, revision=None, cache_dir=None,
                  max_new_tokens=64, length=None, temperature=0.0, top_k=40, top_p=0.95,
                  seed=42, nf4=False, bf16=False, flash=False, fit=False, vram_gb=None, ram_gb=None,
                  host_embeddings=False, stream_embeddings=False, host_layers=0,
                  host_checkpoints=False, async_checkpoints=False, backend="auto",
                  stop_on_eos=True, stream=False, chat=False, system=None, chat_template="auto",
                  quantize_lm_head=False):
    """Generate text from a local or HuggingFace model using native CUDA KV-cache and no PyTorch."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if quantize_lm_head and not (nf4 or fit):
        raise ValueError("--quantize-lm-head requires --nf4 or --fit")
    if chat_template not in CHAT_TEMPLATES:
        raise ValueError(f"Unsupported chat template: {chat_template}")
    resolved_base, _, _ = resolve_model(base, revision=revision, cache_dir=cache_dir)
    config = read_config(resolved_base)
    tokenizer = Tokenizer.from_file(str(resolved_base / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    eos_tokens = set()
    if config.get("eos_token_id") is not None:
        eos_tokens.update(resolve_eos_tokens(config))
    primary_eos = next(iter(eos_tokens), 0)
    use_chat = bool(chat or system is not None)
    if use_chat:
        resolved_template = detect_chat_template(resolved_base, config, tokenizer, chat_template)
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        prompt_ids = encode_chat_prompt(messages, tokenizer, primary_eos, resolved_template)
        stop_token = turn_stop_token_id(resolved_template, tokenizer)
        if stop_token is not None:
            eos_tokens.add(stop_token)
    else:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids:
        raise ValueError("Prompt tokenized to zero tokens")
    max_position = config["max_position_embeddings"]
    total_length = length if length is not None else min(max_position, max(len(prompt_ids) + max_new_tokens, 32))
    if len(prompt_ids) >= max_position:
        raise ValueError(
            f"Prompt length {len(prompt_ids)} exceeds model max_position_embeddings ({max_position}). "
            "Shorten the prompt."
        )
    if len(prompt_ids) >= total_length:
        suggested = min(max_position, len(prompt_ids) + max_new_tokens)
        raise ValueError(
            f"Prompt length {len(prompt_ids)} must be less than context length {total_length}. "
            f"Pass --length {suggested} or shorten the prompt."
        )
    if adapter is not None:
        adapter_weights, rank, alpha, targets = load_adapter_metadata(adapter)
    else:
        adapter_weights, rank, alpha, targets = None, 0, None, None
    if fit:
        nf4 = bf16 = flash = True
        if rank == 0:
            # Zero-initialized lora_B leaves base model logits unchanged.
            rank, alpha, targets = 1, 1.0, ("q_proj",)
        vram_bytes = int(vram_gb * 1e9) if vram_gb is not None else None
        ram_bytes = int(ram_gb * 1e9) if ram_gb is not None else None
        plan_info = auto_fit(config, 1, total_length, rank, targets=targets,
                             vram_bytes=vram_bytes, ram_bytes=ram_bytes)
        if not plan_info["fits"]:
            raise ValueError(plan_info["advice"])
        recommended = plan_info["recommended"]
        # Inference never runs backward, so keep all blocks checkpointed to avoid allocating training activations.
        checkpoint_blocks = True
        activation_storage = "bf16-host" if recommended["host_checkpoints"] else "bf16"
        host_embeddings = host_embeddings or recommended["host_embeddings"]
        stream_embeddings = stream_embeddings or recommended["stream_embeddings"]
        host_layers = host_layers or recommended["host_layers"]
        async_checkpoints = async_checkpoints or recommended["async_checkpoints"]
    else:
        if nf4:
            bf16 = flash = True
            if rank == 0:
                rank, alpha, targets = 1, 1.0, ("q_proj",)
        checkpoint_blocks = bool(nf4 or host_checkpoints)
        if host_checkpoints:
            activation_storage = "bf16-host"
        elif bf16 and flash and rank and checkpoint_blocks:
            activation_storage = "bf16"
        else:
            activation_storage = "gpu"
    dummy_lora = adapter is None and rank > 0
    limit = min(max_new_tokens, total_length - len(prompt_ids))
    generator = np.random.default_rng(seed)
    token_ids = list(prompt_ids)
    generated = []
    stop_reason = "length"
    with Decoder(config, 1, total_length, base=resolved_base, rank=rank, alpha=alpha, targets=targets,
                 adapter=adapter_weights, bf16=bf16, flash=flash, nf4=nf4,
                 checkpoint_blocks=checkpoint_blocks, activation_storage=activation_storage,
                 host_embeddings=host_embeddings, stream_embeddings=stream_embeddings,
                 host_layers=host_layers, async_checkpoints=async_checkpoints,
                 backend=backend, graph=False, quantize_lm_head=quantize_lm_head) as engine:
        if dummy_lora:
            engine.set_lora_enabled(False)
        started = perf_counter()
        prefill_started = perf_counter()
        step_logits = engine.prefill(prompt_ids)
        prefill_seconds = perf_counter() - prefill_started
        decode_started = perf_counter()
        emitted_text = ""
        for step_index in range(limit):
            next_token = sample_next_token(
                step_logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=generator,
            )
            if stop_on_eos and next_token in eos_tokens:
                stop_reason = "eos"
                break
            token_ids.append(next_token)
            generated.append(next_token)
            if stream:
                decoded = tokenizer.decode(generated, skip_special_tokens=True)
                if decoded.startswith(emitted_text):
                    delta = decoded[len(emitted_text):]
                    if delta:
                        sys.stdout.write(delta)
                        sys.stdout.flush()
                    emitted_text = decoded
            if step_index + 1 < limit:
                step_logits = engine.decode_step(next_token)
        decode_seconds = perf_counter() - decode_started
        if stream:
            sys.stdout.write("\n")
            sys.stdout.flush()
        elapsed = perf_counter() - started
        decode_graph = engine.decode_graph_active
    completion = tokenizer.decode(generated, skip_special_tokens=True)
    full_text = tokenizer.decode(token_ids, skip_special_tokens=True)
    return dict(
        ok=True,
        base=str(base),
        adapter=str(adapter) if adapter is not None else None,
        prompt=prompt,
        completion=completion,
        text=full_text,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        stop_reason=stop_reason,
        seconds=elapsed,
        prefill_seconds=prefill_seconds,
        decode_seconds=decode_seconds,
        decode_tokens_per_second=(len(generated) / decode_seconds if decode_seconds > 0 else 0.0),
        tokens_per_second=(len(generated) / elapsed if elapsed > 0 else 0.0),
        kv_cache=True,
        decode_graph=decode_graph,
        quantize_lm_head=bool(quantize_lm_head),
        torch_imported="torch" in sys.modules,
    )
