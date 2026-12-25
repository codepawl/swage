"""Train a native causal decoder on text or prompt/completion JSONL."""
import argparse
import json
import math
from pathlib import Path
from itertools import islice
import shutil
import sys
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer

if __package__:
    from .kernel_cache import default_directory
    from .chat_template import (CHAT_TEMPLATES, detect_chat_template, encode_chat_dpo_pair,
                                encode_chat_sft, resolve_eos_tokens)
    from .decoder import (ACTIVATION_STORAGE, BACKENDS, DEFAULT_LORA_TARGETS, Decoder, attention_budget,
                         read_config, resolve_head_dim, resolve_lora_alpha, resolve_lora_targets, shape,
                         validate_gate, validate_storage)
    from .diloco import DilocoWorker, model_fingerprint, resolve_token
    from .hub import resolve_model
    from .memory_plan import auto_fit
    from .weight_source import WeightSource, fingerprints
else:
    from chat_template import (CHAT_TEMPLATES, detect_chat_template, encode_chat_dpo_pair,
                               encode_chat_sft, resolve_eos_tokens)
    from kernel_cache import default_directory
    from decoder import (ACTIVATION_STORAGE, BACKENDS, DEFAULT_LORA_TARGETS, Decoder, attention_budget,
                         read_config, resolve_head_dim, resolve_lora_alpha, resolve_lora_targets, shape,
                         validate_gate, validate_storage)
    from diloco import DilocoWorker, model_fingerprint, resolve_token
    from hub import resolve_model
    from memory_plan import auto_fit
    from weight_source import WeightSource, fingerprints


def _file_has_messages(path):
    with path.open(encoding="utf-8-sig") as source_file:
        for raw_line in source_file:
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if isinstance(row, dict) and "messages" in row:
                return True
            if isinstance(row, dict) and isinstance(row.get("prompt"), list):
                return True
    return False


def records(path, tokenizer, eos, length, template_name="plain"):
    """Shift exactly once. The last input of a chunk predicts the next chunk's first token."""
    rows = []
    with path.open(encoding="utf-8-sig") as src:
        for line, raw in enumerate(src, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path.name}:{line}")
            if set(row) == {"messages"}:
                rows.append(encode_chat_sft(row["messages"], tokenizer, eos, template_name, length, line))
                continue
            if set(row) == {"text"} and isinstance(row["text"], str):
                ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
                if not ids:
                    raise ValueError(f"Empty text at line {line}")
                start = 0
            elif set(row) == {"prompt", "completion"} and all(isinstance(text, str) for text in row.values()):
                prompt, answer = [tokenizer.encode(row[k], add_special_tokens=False).ids
                                  for k in ("prompt", "completion")]
                if not prompt or not answer:
                    raise ValueError(f"Empty prompt or completion at line {line}.")
                pair_length = len(prompt) + len(answer)
                if pair_length > length:
                    raise ValueError(
                        f"Oversized prompt/completion pair at line {line} ({pair_length} tokens > --length {length}). "
                        f"Pass --length {pair_length} or larger."
                    )
                ids, start = prompt + answer, len(prompt) - 1
            else:
                raise ValueError(f"Expected text, prompt/completion, or messages at {path.name}:{line}")
            ids.append(eos)
            for begin in range(0, len(ids) - 1, length):
                chunk = ids[begin:begin + length + 1]
                x, y = chunk[:-1], chunk[1:]
                y[:start] = [-100] * start
                rows.append((x, y))
    if not rows:
        raise ValueError(f"Empty dataset {path.name}")
    return rows


def dpo_records(path, tokenizer, eos, length, template_name="plain"):
    """Parse DPO JSONL pairs (text prompt or chat messages) and mask prompt tokens."""
    pairs = []
    with path.open(encoding="utf-8-sig") as source_file:
        for line_number, raw_line in enumerate(source_file, 1):
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path.name}:{line_number}")
            if set(row) == {"messages", "chosen", "rejected"}:
                pairs.append(encode_chat_dpo_pair(
                    row["messages"], row["chosen"], row["rejected"],
                    tokenizer, eos, template_name, length, line_number,
                ))
                continue
            if set(row) == {"prompt", "chosen", "rejected"} and isinstance(row["prompt"], list):
                pairs.append(encode_chat_dpo_pair(
                    row["prompt"], row["chosen"], row["rejected"],
                    tokenizer, eos, template_name, length, line_number,
                ))
                continue
            if set(row) != {"prompt", "chosen", "rejected"}:
                raise ValueError(
                    f"Expected prompt/chosen/rejected or messages/chosen/rejected at {path.name}:{line_number}"
                )
            if not all(isinstance(row[key], str) for key in ("prompt", "chosen", "rejected")):
                raise ValueError(f"Expected string prompt, chosen, and rejected at {path.name}:{line_number}")
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
            chosen_ids = tokenizer.encode(row["chosen"], add_special_tokens=False).ids
            rejected_ids = tokenizer.encode(row["rejected"], add_special_tokens=False).ids
            if not prompt_ids or not chosen_ids or not rejected_ids:
                raise ValueError(f"Empty prompt, chosen, or rejected at line {line_number}.")
            needed = max(len(prompt_ids) + len(chosen_ids), len(prompt_ids) + len(rejected_ids))
            if needed > length:
                raise ValueError(
                    f"Oversized DPO pair at line {line_number} ({needed} tokens > --length {length}). "
                    f"Pass --length {needed} or larger."
                )
            prefix = len(prompt_ids) - 1
            encoded_pair = []
            for answer_ids in (chosen_ids, rejected_ids):
                combined = prompt_ids + answer_ids + [eos]
                inputs = combined[:-1]
                labels = combined[1:]
                labels[:prefix] = [-100] * prefix
                encoded_pair.append((inputs, labels))
            pairs.append((encoded_pair[0], encoded_pair[1]))
    if not pairs:
        raise ValueError(f"Empty DPO dataset {path.name}")
    return pairs


def _pad_pair_arrays(pair, length):
    output = []
    for inputs, labels in pair:
        padded_inputs = np.zeros((1, length), dtype=np.int32)
        padded_labels = np.full((1, length), -100, dtype=np.int32)
        count = len(inputs)
        padded_inputs[0, :count] = inputs
        padded_labels[0, :count] = labels
        output.append((padded_inputs, padded_labels))
    return output[0], output[1]


def compute_dpo_references(engine, pairs, length):
    refs = []
    for pair in pairs:
        (chosen_x, chosen_y), (rejected_x, rejected_y) = _pad_pair_arrays(pair, length)
        ref_w = engine.logprob(chosen_x, chosen_y, use_lora=False)
        ref_l = engine.logprob(rejected_x, rejected_y, use_lora=False)
        refs.append((ref_w, ref_l))
    return refs


def evaluate_dpo(engine, pairs, ref_logprobs, length, beta):
    loss_sum = 0.0
    margin_sum = 0.0
    acc_sum = 0.0
    for pair, (ref_w, ref_l) in zip(pairs, ref_logprobs):
        (chosen_x, chosen_y), (rejected_x, rejected_y) = _pad_pair_arrays(pair, length)
        pol_w = engine.logprob(chosen_x, chosen_y, use_lora=True)
        pol_l = engine.logprob(rejected_x, rejected_y, use_lora=True)
        margin = beta * ((pol_w - ref_w) - (pol_l - ref_l))
        neg_margin = -margin
        pair_loss = (neg_margin + math.log1p(math.exp(-neg_margin))
                     if neg_margin > 0.0 else math.log1p(math.exp(neg_margin)))
        loss_sum += pair_loss
        margin_sum += margin
        acc_sum += 1.0 if margin > 0.0 else 0.0
    total = len(pairs)
    return loss_sum / total, acc_sum / total, margin_sum / total


def train_dpo_epoch(engine, pairs, ref_logprobs, order, args, progress, save, worker=None):
    position = progress["position"]
    loss_sum = progress["loss_sum"]
    seen_pairs = progress["pairs"]
    acc_sum = progress["reward_acc_sum"]
    margin_sum = progress["margin_sum"]
    while position < len(order):
        indices = order[position:position + args.accumulate_steps]
        group_pairs = [_pad_pair_arrays(pairs[index], args.length) for index in indices]
        group_refs = [ref_logprobs[index] for index in indices]
        rate = rate_at(args, engine.step + 1)
        stats = engine.update_dpo_group(
            group_pairs, group_refs, beta=args.beta, lr=rate, max_grad_norm=args.max_grad_norm,
        )
        if worker is not None:
            worker.after_step(engine, engine.step)
        group_size = len(indices)
        seen_pairs += group_size
        loss_sum += stats["loss"] * group_size
        acc_sum += stats["accuracy"] * group_size
        margin_sum += stats["margin"] * group_size
        position = min(len(order), position + group_size)
        if position < len(order):
            stopping = engine.step == args.stop_after
            if stopping or (args.checkpoint_every and engine.step % args.checkpoint_every == 0):
                save(dict(position=position, loss_sum=loss_sum, pairs=seen_pairs,
                          reward_acc_sum=acc_sum, margin_sum=margin_sum))
                print(json.dumps(dict(step=engine.step, epoch_rows=position, pairs=seen_pairs,
                                      lr=rate, grad_norm=stats["grad_norm"],
                                      reward_acc=stats["accuracy"], margin=stats["margin"],
                                      stopped=stopping)), flush=True)
            if stopping:
                return None
    return loss_sum / seen_pairs, acc_sum / seen_pairs, margin_sum / seen_pairs


def pack_records(rows, length):
    """Pack variable-length examples using deterministic Best-Fit Decreasing."""
    indexed = sorted(enumerate(rows), key=lambda item: (-len(item[1][0]), item[0]))
    bins = []
    remaining = []
    for _, (inputs, labels) in indexed:
        size = len(inputs)
        best_index = None
        best_left = length + 1
        for bin_index, left in enumerate(remaining):
            if left >= size and left < best_left:
                best_index = bin_index
                best_left = left
        if best_index is None:
            bins.append([(inputs, labels)])
            remaining.append(length - size)
        else:
            bins[best_index].append((inputs, labels))
            remaining[best_index] -= size
    packed_rows = []
    total_tokens = 0
    for items in bins:
        packed_inputs = []
        packed_labels = []
        packed_positions = []
        packed_documents = []
        for document_index, (inputs, labels) in enumerate(items):
            item_length = len(inputs)
            packed_inputs.extend(inputs)
            packed_labels.extend(labels)
            packed_positions.extend(range(item_length))
            packed_documents.extend([document_index] * item_length)
            total_tokens += item_length
        packed_rows.append((packed_inputs, packed_labels, packed_positions, packed_documents))
    capacity = len(packed_rows) * length
    stats = dict(
        packed=True,
        unpacked_rows=len(rows),
        packed_rows=len(packed_rows),
        pack_ratio=len(rows) / len(packed_rows),
        token_utilization=total_tokens / capacity if capacity else 0.0,
    )
    return packed_rows, stats


def batches(rows, batch, length, order, packed=False):
    for begin in range(0, len(order), batch):
        inputs = np.zeros((batch, length), np.int32)
        labels = np.full_like(inputs, -100)
        if packed:
            positions = np.zeros((batch, length), np.int32)
            documents = np.zeros((batch, length), np.int32)
            for row_offset, row_index in enumerate(order[begin:begin + batch]):
                tokens, targets, pos_ids, doc_ids = rows[row_index]
                count = len(tokens)
                inputs[row_offset, :count] = tokens
                labels[row_offset, :count] = targets
                positions[row_offset, :count] = pos_ids
                documents[row_offset, :count] = doc_ids
                if count < length:
                    documents[row_offset, count:] = doc_ids[-1] + 1
            yield inputs, labels, positions, documents
        else:
            for row_offset, row_index in enumerate(order[begin:begin + batch]):
                tokens, targets = rows[row_index]
                inputs[row_offset, :len(tokens)], labels[row_offset, :len(tokens)] = tokens, targets
            yield inputs, labels


def epoch(model, rows, order, train, packed=False):
    total, count = 0., 0
    for item in batches(rows, *model.dims[:2], order, packed=packed):
        if packed:
            inputs, labels, positions, documents = item
            supervised = int(np.count_nonzero(labels != -100))
            total += supervised * model.run(
                inputs, labels, train=train, positions=positions, documents=documents
            )
        else:
            inputs, labels = item
            supervised = int(np.count_nonzero(labels != -100))
            total += supervised * model.run(inputs, labels, train=train)
        count += supervised
    return total / count


def epoch_order(seed, epoch, length):
    """Deterministic SplitMix64 Fisher-Yates order shared byte-for-byte with Rust."""
    mask = 0xFFFFFFFFFFFFFFFF
    state = ((int(seed) & mask) ^ ((int(epoch) * 0x9E3779B97F4A7C15) & mask)) & mask
    order = list(range(length))
    for i in range(length - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        j = z % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def rate_at(args, step):
    """Linear warmup followed by optional linear decay to a tenth of the peak."""
    if step <= args.warmup_steps:
        return args.lr * step / args.warmup_steps
    if args.decay_steps:
        fraction = min(1., (step - args.warmup_steps) / args.decay_steps)
        return args.lr * (1. - .9 * fraction)
    return args.lr


def train_epoch(engine, rows, order, args, progress, save, worker=None):
    position = progress["position"]
    loss_sum = progress["loss_sum"]
    labelled = progress["labelled"]
    updates_in_epoch = progress.get("updates_in_epoch", 0)
    iterator = batches(rows, args.batch, args.length, order[position:], packed=args.pack)
    while True:
        if args.target_tokens_per_step > 0:
            group = []
            count = 0
            for item in iterator:
                group.append(item)
                count += int(np.count_nonzero(item[1] != -100))
                if count >= args.target_tokens_per_step:
                    break
            if not group:
                break
        else:
            group = list(islice(iterator, args.accumulate_steps))
            if not group:
                break
            count = sum(int(np.count_nonzero(item[1] != -100)) for item in group)
        rate = rate_at(args, engine.step + 1)
        if args.target_tokens_per_step == 0 and args.accumulate_steps == 1 and not args.max_grad_norm and rate == args.lr:
            if args.pack:
                inputs, labels, positions, documents = group[0]
                loss = engine.run(inputs, labels, positions=positions, documents=documents)
            else:
                loss = engine.run(*group[0])
        else:
            loss = engine.update(group, lr=rate, max_grad_norm=args.max_grad_norm)
        if worker is not None:
            worker.after_step(engine, engine.step)
        updates_in_epoch += 1
        labelled += count
        loss_sum += count * loss
        position = min(len(rows), position + len(group)*args.batch)
        if position < len(rows):
            stopping = engine.step == args.stop_after
            if stopping or (args.checkpoint_every and engine.step % args.checkpoint_every == 0):
                save_state = dict(position=position, loss_sum=loss_sum, labelled=labelled)
                if args.target_tokens_per_step > 0:
                    save_state["updates_in_epoch"] = updates_in_epoch
                save(save_state)
                print(json.dumps(dict(step=engine.step, epoch_rows=position, labelled_tokens=labelled,
                                      lr=rate, grad_norm=engine.last_grad_norm, stopped=stopping)), flush=True)
            if stopping:
                return None
    return loss_sum / labelled


def checkpoint(path, engine, signature, history, progress=None):
    meta = {"signature": signature, "step": str(engine.step), "history": json.dumps(history)}
    if progress is not None:
        meta["progress"] = json.dumps(progress, allow_nan=False)
    state = {name: engine.read(name) for name in engine.names}
    state["adam.m"] = engine.read(-1)
    state["adam.v"] = engine.read(-2)
    tmp = path.with_suffix(".tmp")
    save_file(state, tmp, metadata=meta)
    tmp.replace(path)


def restore(path, engine):
    with safe_open(path, framework="numpy") as f:
        for name in engine.names:
            engine.write(name, f.get_tensor(name))
        engine.write(-1, f.get_tensor("adam.m"))
        engine.write(-2, f.get_tensor("adam.v"))


def fit(a):
    if (a.accumulate_steps < 1 or min(a.warmup_steps, a.decay_steps, a.checkpoint_every, a.stop_after,
                                      a.target_tokens_per_step) < 0
            or not math.isfinite(a.max_grad_norm) or a.max_grad_norm < 0):
        raise ValueError("Use positive accumulation and nonnegative finite optimizer controls")
    if a.target_tokens_per_step > 0 and a.accumulate_steps != 1:
        raise ValueError("Use either --target-tokens-per-step or --accumulate-steps, not both.")
    if a.diloco:
        if a.resume:
            raise ValueError("--diloco cannot be combined with --resume yet")
        if a.diloco_sync_every < 1:
            raise ValueError("--diloco-sync-every must be positive")
        if a.diloco_fragments < 1:
            raise ValueError("--diloco-fragments must be positive")
        if not (math.isfinite(a.diloco_alpha) and 0.0 < a.diloco_alpha <= 1.0):
            raise ValueError("--diloco-alpha must lie in (0, 1]")
    if a.shard_count < 0:
        raise ValueError("--shard-count must be nonnegative")
    if a.shard_count > 0 and not 0 <= a.shard_index < a.shard_count:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < shard_count")
    if a.dpo:
        if a.rank <= 0 or a.scratch:
            raise ValueError("--dpo requires a pretrained base and a positive --rank")
        if a.batch != 1:
            raise ValueError("--dpo requires --batch 1 (use --accumulate-steps for larger groups)")
        if a.pack:
            raise ValueError("--dpo does not support --pack")
        if a.target_tokens_per_step > 0:
            raise ValueError("--dpo does not support --target-tokens-per-step")
        if not (math.isfinite(a.beta) and a.beta > 0.0):
            raise ValueError("--beta must be finite and positive")
    if a.host_checkpoints:
        a.checkpoint_blocks = True
        a.activation_storage = "bf16-host"
    if a.fit:
        if a.scratch or a.rank <= 0:
            raise ValueError("--fit requires a pretrained base and a positive --rank")
        a.nf4 = a.bf16 = a.flash = a.checkpoint_blocks = True
        if not a.no_tune:
            a.tune = True
    if a.stream_embeddings:
        a.host_embeddings = True
    if a.host_embeddings and not a.nf4:
        raise ValueError("--host-embeddings requires --nf4")
    if a.nf4_cache is not None and not a.nf4:
        raise ValueError("--nf4-cache requires --nf4")
    if a.nf4:
        if a.rank <= 0 or a.scratch:
            raise ValueError("--nf4 requires a pretrained base and a positive --rank")
        a.bf16 = a.flash = True
    if a.epochs <= 0 or a.length <= 0 or a.batch <= 0 or a.seed < 0:
        raise ValueError("Use positive epochs, length and batch, and a nonnegative seed")
    if a.tune and not (a.bf16 and a.rank > 0):
        raise ValueError("--tune requires --bf16 and a positive --rank")
    if a.backend in ("cudnn", "cutlass") and not (a.bf16 and a.flash):
        raise ValueError("A vendor backend requires --bf16 --flash")
    if a.scratch and a.rank:
        raise ValueError("Training from scratch requires full updates")
    if not a.scratch:
        resolved_base, repo_id, _ = resolve_model(a.base, revision=a.revision, cache_dir=a.cache_dir)
        a.base = resolved_base
        if repo_id and not a.base_id:
            a.base_id = repo_id
    cfg = read_config(a.base)
    depth = cfg["num_hidden_layers"]
    if a.checkpoint_layers is not None:
        if not 0 <= a.checkpoint_layers <= depth:
            raise ValueError("Use 0 to depth checkpoint layers")
        if (a.host_checkpoints or a.activation_storage in ("host", "bf16-host")) and a.checkpoint_layers < depth:
            raise ValueError("Host checkpoints require checkpointing all layers")
        if a.host_layers and a.checkpoint_layers < depth:
            raise ValueError("Host layers require checkpointing all layers")
        a.checkpoint_blocks = a.checkpoint_layers > 0
        if a.checkpoint_layers == 0 and a.activation_storage == "bf16":
            a.activation_storage = "gpu"
    if a.fit:
        vram_bytes = int(a.vram_gb * 1e9) if a.vram_gb is not None else None
        ram_bytes = int(a.ram_gb * 1e9) if a.ram_gb is not None else None
        planner_accumulate = max(2, a.accumulate_steps) if a.target_tokens_per_step else a.accumulate_steps
        fit_plan = auto_fit(cfg, a.batch, a.length, a.rank, targets=a.targets,
                            accumulate_steps=planner_accumulate, dpo=a.dpo,
                            vram_bytes=vram_bytes, ram_bytes=ram_bytes)
        if not fit_plan["fits"]:
            raise ValueError(fit_plan["advice"])
        recommended = fit_plan["recommended"]
        if a.checkpoint_layers is None:
            a.checkpoint_layers = recommended["checkpoint_layers"]
            a.checkpoint_blocks = recommended["checkpoint_blocks"]
            a.activation_storage = recommended["activation_storage"]
            a.host_checkpoints = recommended["host_checkpoints"]
        elif recommended["host_checkpoints"] and a.checkpoint_layers == depth:
            a.activation_storage = recommended["activation_storage"]
            a.host_checkpoints = True
        else:
            a.host_checkpoints = a.host_checkpoints and a.checkpoint_layers == depth
        a.host_embeddings = a.host_embeddings or recommended["host_embeddings"]
        a.stream_embeddings = a.stream_embeddings or recommended["stream_embeddings"]
        a.async_checkpoints = a.async_checkpoints or (recommended["async_checkpoints"] and a.checkpoint_layers == depth)
        if not a.host_layers and a.checkpoint_layers == depth:
            a.host_layers = recommended["host_layers"]
        print(json.dumps(dict(
            fit_plan=recommended,
            estimated_bytes=fit_plan["estimated_bytes"],
            budget_bytes=fit_plan["budget_bytes"],
            total_host_bytes=fit_plan["total_host_bytes"],
        )), flush=True)
        fit_kept_layers = depth - a.checkpoint_layers
        estimated_gb = fit_plan["estimated_bytes"] / 1e9
        vram_limit_gb = fit_plan["vram_budget_bytes"] / 1e9
        offload_tags = []
        if a.stream_embeddings:
            offload_tags.append("stream-embeddings")
        elif a.host_embeddings:
            offload_tags.append("host-embeddings")
        if a.host_checkpoints:
            offload_tags.append("host-checkpoints")
        if a.host_layers:
            offload_tags.append(f"{a.host_layers} host layers")
        tag_suffix = f", {', '.join(offload_tags)}" if offload_tags else ""
        if fit_kept_layers > 0:
            print(
                f"[fit] {fit_kept_layers}/{depth} layers cached in VRAM "
                f"({a.checkpoint_layers} checkpointed) to skip backward recompute "
                f"({estimated_gb:.2f}/{vram_limit_gb:.2f} GB VRAM{tag_suffix}).",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[fit] All {depth} layers checkpointed to fit "
                f"{vram_limit_gb:.2f} GB VRAM ({estimated_gb:.2f} GB est.{tag_suffix}).",
                file=sys.stderr,
                flush=True,
            )
    effective_ckpt = (depth if a.checkpoint_blocks else 0) if a.checkpoint_layers is None else a.checkpoint_layers
    dims = shape(cfg, a.batch, a.length, a.rank)
    targets = resolve_lora_targets(a.targets, a.rank)
    alpha = resolve_lora_alpha(a.alpha, a.rank)
    custom_alpha = bool(a.rank and alpha != float(a.rank))
    custom_targets = bool(a.rank and targets != DEFAULT_LORA_TARGETS)
    validate_gate(a.experimental_gate, a.nf4, a.host_embeddings, a.batch * a.length, dims[5], targets)
    validate_storage(a.activation_storage, a.bf16, a.flash, a.rank, a.checkpoint_blocks, dims[-1])
    head_dim = resolve_head_dim(cfg)
    if a.flash and head_dim not in ((64, 128) if a.bf16 else (64,)):
        raise ValueError("Flash attention requires head dimension 64 or BF16 with dimension 128")
    eos = resolve_eos_tokens(cfg)[0]
    tokenizer = Tokenizer.from_file(str(a.base / "tokenizer.json"))
    if max(tokenizer.get_vocab().values()) >= cfg["vocab_size"]:
        raise ValueError("Tokenizer emits IDs outside the model vocabulary")
    tokenizer.no_truncation()
    tokenizer.no_padding()
    resolved_template = detect_chat_template(a.base, cfg, tokenizer, a.chat_template)
    used_chat = _file_has_messages(a.train) or _file_has_messages(a.valid)
    if a.pack and a.backend in ("cudnn", "cutlass"):
        raise ValueError("--pack requires the native or auto attention backend")
    if a.dpo:
        train, valid = [
            dpo_records(path_item, tokenizer, eos, a.length, template_name=resolved_template)
            for path_item in (a.train, a.valid)
        ]
        pack_stats = None
    else:
        train, valid = [
            records(dataset_path, tokenizer, eos, a.length, template_name=resolved_template)
            for dataset_path in (a.train, a.valid)
        ]
        pack_stats = None
    if used_chat:
        print(
            f"[chat] Formatted {len(train)} train / {len(valid)} valid conversations "
            f"with template '{resolved_template}' (assistant-only loss masking).",
            file=sys.stderr,
            flush=True,
        )
    if a.pack:
        train, pack_stats = pack_records(train, a.length)
        valid, valid_pack_stats = pack_records(valid, a.length)
        print(json.dumps(dict(train_packing=pack_stats, valid_packing=valid_pack_stats)), flush=True)
        if a.target_tokens_per_step == 0 and pack_stats["pack_ratio"] >= 2.0:
            ratio = pack_stats["pack_ratio"]
            print(
                f"[hint] --pack reduced steps/epoch by {ratio:.1f}x "
                f"({pack_stats['unpacked_rows']} -> {pack_stats['packed_rows']} rows). "
                f"Pass --target-tokens-per-step {a.length} to keep batch token budget fixed, "
                f"or consider scaling --lr by ~{math.sqrt(ratio):.1f}x.",
                file=sys.stderr,
                flush=True,
            )
    elif not a.dpo and len(train) >= 4:
        average_length = sum(len(item[0]) for item in train) / len(train)
        if average_length <= 0.6 * a.length:
            padding_percent = (1.0 - average_length / a.length) * 100.0
            print(
                f"[hint] Training rows average {average_length:.0f} tokens inside --length {a.length} "
                f"({padding_percent:.0f}% padding). Pass --pack for faster SFT training.",
                file=sys.stderr,
                flush=True,
            )
    source = None if a.scratch else WeightSource(a.base)
    base_hashes = source.hashes if source else fingerprints([a.base/"config.json", a.base/"tokenizer.json"])
    signature_files = base_hashes[:2] + fingerprints([a.train, a.valid]) + base_hashes[2:]
    sig = dict(files=signature_files, scratch=a.scratch, rank=a.rank,
               seed=a.seed, lr=a.lr, wd=a.wd, batch=a.batch, length=a.length, graph=not a.no_graph)
    if a.nf4:
        sig["nf4"] = True
        if a.experimental_gate:
            sig["experimental_gate"] = a.experimental_gate
    if a.bf16 or a.flash:
        sig.update(bf16=a.bf16, flash=a.flash, tune=a.tune)
    workspace = attention_budget(a.workspace_mib, dims, a.nf4, a.checkpoint_blocks)
    if a.bf16 and a.flash:
        sig.update(backend=a.backend, workspace_mib=workspace)
    if a.checkpoint_blocks:
        sig["checkpoint_blocks"] = True
    if 0 < effective_ckpt < depth:
        sig["checkpoint_layers"] = effective_ckpt
    # Host and GPU keep identical precision, so either can resume the other.
    if a.activation_storage in ("bf16", "bf16-host"):
        sig["activation_storage"] = "bf16"
    if a.accumulate_steps != 1 or a.max_grad_norm or a.warmup_steps or a.decay_steps:
        sig.update(accumulate_steps=a.accumulate_steps, max_grad_norm=a.max_grad_norm,
                   warmup_steps=a.warmup_steps, decay_steps=a.decay_steps)
    if custom_targets:
        sig["lora_targets"] = list(targets)
    if custom_alpha:
        sig["lora_alpha"] = int(alpha) if alpha.is_integer() else alpha
    if a.pack:
        sig["pack"] = True
    if a.target_tokens_per_step > 0:
        sig["target_tokens_per_step"] = a.target_tokens_per_step
    if a.dpo:
        sig["dpo"] = True
        sig["beta"] = a.beta
    if a.chat_template != "auto" or used_chat:
        sig["chat_template"] = resolved_template
    signature = json.dumps(sig, sort_keys=True)
    path = a.output / "last.safetensors"
    step, history = 0, []
    fresh = (dict(position=0, loss_sum=0., pairs=0, reward_acc_sum=0., margin_sum=0.)
             if a.dpo else dict(position=0, loss_sum=0., labelled=0))
    progress = fresh
    if a.resume:
        with safe_open(path, framework="numpy") as f:
            meta = f.metadata()
            saved = json.loads(meta["signature"])
            # Older BF16 Flash checkpoints used only the built-in backend.
            if saved.get("bf16") and saved.get("flash") and "backend" not in saved:
                saved.update(backend="native", workspace_mib=workspace)
            if a.workspace_mib is None and "workspace_mib" in saved and "workspace_mib" in sig:
                # Keep the original workspace on resume, including older 256 MiB runs.
                workspace = attention_budget(saved["workspace_mib"], dims, a.nf4, a.checkpoint_blocks)
                sig["workspace_mib"] = workspace
                signature = json.dumps(sig, sort_keys=True)
            if json.dumps(saved, sort_keys=True) != signature:
                raise ValueError("Inputs or settings changed since checkpoint")
            step, history = int(meta["step"]), json.loads(meta["history"])
            if a.stop_after and a.stop_after <= step:
                raise ValueError("Increase --stop-after beyond the saved optimizer step")
            if "progress" in meta:
                progress = json.loads(meta["progress"])
                position = progress["position"]
                group_rows = a.batch * a.accumulate_steps
                completed = history[-1]["step"] if history else 0
                if a.dpo:
                    if (type(position) is not int or not 0 < position < len(train) or position % group_rows
                            or completed + position // group_rows != step
                            or type(progress.get("pairs")) is not int or progress["pairs"] != position
                            or not math.isfinite(progress["loss_sum"])
                            or not math.isfinite(progress.get("reward_acc_sum", math.nan))
                            or not math.isfinite(progress.get("margin_sum", math.nan))):
                        raise ValueError("Invalid checkpoint progress. Resume a complete saved update.")
                elif a.target_tokens_per_step > 0:
                    updates_in_epoch = progress.get("updates_in_epoch")
                    if (type(position) is not int or not 0 < position < len(train) or position % a.batch
                            or type(updates_in_epoch) is not int or updates_in_epoch < 1
                            or completed + updates_in_epoch != step
                            or type(progress["labelled"]) is not int or not 0 < progress["labelled"] <= position*a.length
                            or not math.isfinite(progress["loss_sum"])):
                        raise ValueError("Invalid checkpoint progress. Resume a complete saved update.")
                else:
                    if (type(position) is not int or not 0 < position < len(train) or position % group_rows
                            or completed + position // group_rows != step
                            or type(progress["labelled"]) is not int or not 0 < progress["labelled"] <= position*a.length
                            or not math.isfinite(progress["loss_sum"])):
                        raise ValueError("Invalid checkpoint progress. Resume a complete saved update.")
            if a.epochs <= len(history):
                raise ValueError("Increase total epochs to resume")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
    with Decoder(cfg, a.batch, a.length, base=None if a.scratch else a.base, rank=a.rank,
                 alpha=alpha if a.rank else None, targets=targets if a.rank else None,
                 lr=a.lr, wd=a.wd, graph=not a.no_graph, step=step, seed=a.seed,
                 bf16=a.bf16, flash=a.flash, nf4=a.nf4, host_embeddings=a.host_embeddings,
                 stream_embeddings=a.stream_embeddings,
                 host_layers=a.host_layers, async_checkpoints=a.async_checkpoints,
                 experimental_gate=a.experimental_gate, checkpoint_blocks=a.checkpoint_blocks,
                 checkpoint_layers=effective_ckpt, backend=a.backend, workspace_mib=workspace,
                 activation_storage=a.activation_storage, kernel_cache=a.kernel_cache,
                 nf4_cache=a.nf4_cache, _source=source, packed=a.pack) as engine:
        if source:
            source.verify(a.base)
        if engine.attention:
            print(json.dumps(dict(attention=engine.attention, setup_s=engine.setup_s, profile=engine.profile,
                                  activation_storage=a.activation_storage, buffer_bytes=engine.buffer_bytes)), flush=True)
        if a.resume:
            restore(path, engine)
        if a.tune:
            started = perf_counter()
            plans = engine.tune()
            print(json.dumps(dict(selected_plans=plans, tuning_seconds=perf_counter()-started, profile=engine.profile)), flush=True)
        diloco_worker = None
        shard_index = a.shard_index if a.shard_index >= 0 else 0
        shard_count = a.shard_count if a.shard_count > 0 else 1
        if a.diloco:
            diloco_worker = DilocoWorker(
                url=a.diloco,
                sync_every=a.diloco_sync_every,
                fragments=a.diloco_fragments,
                alpha=a.diloco_alpha,
                quant=a.diloco_quant,
                overlap=not a.diloco_no_overlap,
                token=resolve_token(a.diloco_token),
            )
            fingerprint_dims = (*dims, head_dim) if head_dim * dims[3] != dims[2] else dims
            fingerprint = model_fingerprint(fingerprint_dims, targets, alpha)
            auto_shard_index, auto_shard_count = diloco_worker.register(engine, fingerprint)
            if a.shard_count == 0:
                shard_count = auto_shard_count
                shard_index = auto_shard_index if a.shard_index < 0 else a.shard_index % shard_count
            if len(train) < shard_count:
                diloco_worker.close()
                raise ValueError(f"Training dataset ({len(train)} rows) is smaller than shard_count ({shard_count})")
            print(
                f"[diloco] Connected worker {diloco_worker.worker_id} to {diloco_worker.url}: "
                f"shard {shard_index}/{shard_count}, fragments={diloco_worker.fragments}, "
                f"sync_every={a.diloco_sync_every}, quant={a.diloco_quant}, "
                f"overlap={'on' if diloco_worker.overlap else 'off'}.",
                file=sys.stderr,
                flush=True,
            )
        try:
            if a.dpo:
                ref_started = perf_counter()
                train_refs = compute_dpo_references(engine, train, a.length)
                valid_refs = compute_dpo_references(engine, valid, a.length)
                print(
                    f"[dpo] Computed reference log-probs for {len(train)} train / {len(valid)} valid pairs "
                    f"in {perf_counter()-ref_started:.2f}s (0 extra base VRAM).",
                    file=sys.stderr,
                    flush=True,
                )
                init_loss, init_acc, init_margin = evaluate_dpo(engine, valid, valid_refs, a.length, a.beta)
                print(json.dumps(dict(step=step, trainable=engine.count, initial_valid_loss=init_loss,
                                      initial_valid_reward_acc=init_acc, initial_valid_margin=init_margin)), flush=True)
                best = min((r["valid_loss"] for r in history), default=math.inf)
                for i in range(len(history) + 1, a.epochs + 1):
                    order = epoch_order(a.seed, i, len(train))
                    if shard_count > 1:
                        order = order[shard_index::shard_count]
                    result = train_dpo_epoch(
                        engine, train, train_refs, order, a, progress,
                        lambda current: checkpoint(path, engine, signature, history, current),
                        worker=diloco_worker,
                    )
                    if result is None:
                        return
                    train_loss, train_acc, train_margin = result
                    diloco_summary = diloco_worker.flush(engine, engine.step) if diloco_worker is not None else None
                    progress = fresh
                    valid_loss, valid_acc, valid_margin = evaluate_dpo(engine, valid, valid_refs, a.length, a.beta)
                    if valid_loss < best:
                        engine.export(a.output / "best", cfg, a.base_id or a.base.name)
                        best = valid_loss
                    row = dict(
                        epoch=i, step=engine.step, dpo=True, beta=a.beta,
                        train_loss=train_loss, train_reward_acc=train_acc, train_margin=train_margin,
                        valid_loss=valid_loss, valid_reward_acc=valid_acc, valid_margin=valid_margin,
                        best_loss=best,
                    )
                    if "accumulate_steps" in sig:
                        row.update(lr=rate_at(a, engine.step), grad_norm=engine.last_grad_norm,
                                   accumulate_steps=a.accumulate_steps)
                    if a.nf4:
                        row.update(nf4=True, nf4_count=engine.nf4_count, host_embeddings=a.host_embeddings,
                                   stream_embeddings=a.stream_embeddings, host_layers=a.host_layers,
                                   async_checkpoints=a.async_checkpoints)
                    if a.bf16 or a.flash:
                        row.update(bf16=a.bf16, flash=a.flash, tune=a.tune)
                    if custom_targets:
                        row["lora_targets"] = list(targets)
                    if custom_alpha:
                        row["lora_alpha"] = int(alpha) if alpha.is_integer() else alpha
                    if 0 < effective_ckpt < depth:
                        row["checkpoint_layers"] = effective_ckpt
                    if diloco_summary is not None:
                        row["diloco"] = diloco_summary
                    if engine.attention:
                        row.update(attention=engine.attention, activation_storage=a.activation_storage,
                                   buffer_bytes=engine.buffer_bytes, profile=engine.profile)
                    history.append(row)
                    checkpoint(path, engine, signature, history)
                    metrics_temp = a.output / "metrics.tmp"
                    metrics_temp.write_text(json.dumps(history, indent=2), encoding="utf8")
                    metrics_temp.replace(a.output / "metrics.json")
                    print(json.dumps(row), flush=True)
                    if engine.step == a.stop_after:
                        return
                return
            before = epoch(engine, valid, range(len(valid)), False, packed=a.pack)
            print(json.dumps(dict(step=step, trainable=engine.count, initial_valid_loss=before)), flush=True)
            best = min((r["valid_loss"] for r in history), default=math.inf)
            for i in range(len(history) + 1, a.epochs + 1):
                order = epoch_order(a.seed, i, len(train))
                if shard_count > 1:
                    order = order[shard_index::shard_count]
                loss = train_epoch(engine, train, order, a, progress,
                                   lambda current: checkpoint(path, engine, signature, history, current),
                                   worker=diloco_worker)
                if loss is None:
                    return
                diloco_summary = diloco_worker.flush(engine, engine.step) if diloco_worker is not None else None
                progress = fresh
                valid_loss = epoch(engine, valid, range(len(valid)), False, packed=a.pack)
                if valid_loss < best:
                    engine.export(a.output / "best", cfg, a.base_id or a.base.name)
                    if not a.rank:
                        shutil.copyfile(a.base / "tokenizer.json", a.output / "best/tokenizer.json")
                    best = valid_loss
                row = dict(epoch=i, step=engine.step, train_loss=loss, valid_loss=valid_loss, best_loss=best)
                if "accumulate_steps" in sig:
                    row.update(lr=rate_at(a, engine.step), grad_norm=engine.last_grad_norm,
                               accumulate_steps=a.accumulate_steps)
                if a.nf4:
                    row.update(nf4=True, nf4_count=engine.nf4_count, host_embeddings=a.host_embeddings, stream_embeddings=a.stream_embeddings,
                               host_layers=a.host_layers, async_checkpoints=a.async_checkpoints)
                    if a.experimental_gate:
                        row["experimental_gate"] = a.experimental_gate
                if a.bf16 or a.flash:
                    row.update(bf16=a.bf16, flash=a.flash, tune=a.tune)
                if custom_targets:
                    row["lora_targets"] = list(targets)
                if custom_alpha:
                    row["lora_alpha"] = int(alpha) if alpha.is_integer() else alpha
                if a.pack:
                    row["pack"] = True
                if 0 < effective_ckpt < depth:
                    row["checkpoint_layers"] = effective_ckpt
                if a.target_tokens_per_step > 0:
                    row["target_tokens_per_step"] = a.target_tokens_per_step
                    row["lr"] = rate_at(a, engine.step)
                    row["grad_norm"] = engine.last_grad_norm
                if diloco_summary is not None:
                    row["diloco"] = diloco_summary
                if engine.attention:
                    row.update(attention=engine.attention, activation_storage=a.activation_storage,
                               buffer_bytes=engine.buffer_bytes, profile=engine.profile)
                history.append(row)
                checkpoint(path, engine, signature, history)
                metrics_temp = a.output / "metrics.tmp"
                metrics_temp.write_text(json.dumps(history, indent=2), encoding="utf8")
                metrics_temp.replace(a.output / "metrics.json")
                print(json.dumps(row), flush=True)
                if engine.step == a.stop_after:
                    return
        finally:
            if diloco_worker is not None:
                diloco_worker.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "valid", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--scratch", action="store_true", help="Initialize all parameters from the seed")
    p.add_argument("--host-layers", type=int, default=0, help="Prefetch NF4 codes from RAM for the first N blocks")
    p.add_argument("--host-checkpoints", action="store_true", help="Shorthand for --checkpoint-blocks --activation-storage bf16-host")
    p.add_argument("--fit", action="store_true", help="Automatically choose NF4 offload flags for available VRAM and RAM")
    p.add_argument("--vram-gb", type=float, help="Override detected free VRAM budget in decimal GB for --fit")
    p.add_argument("--ram-gb", type=float, help="Override detected free RAM budget in decimal GB for --fit")
    p.add_argument("--async-checkpoints", action="store_true", help="Overlap host checkpoint copies with compute")
    p.add_argument("--stream-embeddings", action="store_true", help="Read requested input rows from the BF16 shard")
    p.add_argument("--host-embeddings", action="store_true", help="Keep untied NF4 input embeddings in host RAM")
    p.add_argument("--experimental-gate", type=int, choices=(64, 192), default=0,
                   help="Opt in to fused NF4 gate/up tiles with an experimental build")
    p.add_argument("--nf4-cache", type=Path, help="Cache packed projections in a private local directory")
    p.add_argument("--nf4", action="store_true", help="Quantize frozen projections to NF4-64 and enable BF16 flash LoRA")
    p.add_argument("--rank", type=int, default=0, help="Positive rank enables LoRA")
    p.add_argument("--alpha", type=float, help="LoRA scaling alpha (defaults to rank)")
    p.add_argument("--targets", help="Comma-separated LoRA targets or preset (qv, attn, mlp, all)")
    p.add_argument("--base-id", help="Base identifier for the exported adapter metadata")
    p.add_argument("--revision", help="HuggingFace revision or commit SHA when base is a repo ID")
    p.add_argument("--cache-dir", type=Path, help="Model cache directory for HuggingFace downloads")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bf16", action="store_true", help="BF16 matrix products with FP32 accumulation")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--kernel-cache", type=Path, default=default_directory(),
                       help="Local attention and GEMM tuning directory for BF16 LoRA")
    cache.add_argument("--no-kernel-cache", dest="kernel_cache", action="store_const", const=None,
                       help="Profile from scratch without reading or writing tuning hints")
    tune_group = p.add_mutually_exclusive_group()
    tune_group.add_argument("--tune", action="store_true", help="Profile cuBLASLt kernels once before BF16 LoRA (auto-enabled by --fit)")
    tune_group.add_argument("--no-tune", action="store_true", help="Skip cuBLASLt kernel tuning when using --fit")
    p.add_argument("--flash", action="store_true", help="Tiled causal attention for head dimension 64 or BF16 with dimension 128")
    p.add_argument("--backend", choices=BACKENDS, default="auto",
                   help="BF16 Flash training backend. Auto profiles the installed kernels")
    p.add_argument("--workspace-mib", type=int, help="Set a hard limit for the SDPA workspace in MiB")
    p.add_argument("--activation-storage", choices=ACTIVATION_STORAGE, default="gpu",
                   help="Block residuals for BF16 Flash LoRA. gpu/host use FP32. bf16/bf16-host use BF16.")
    p.add_argument("--checkpoint-blocks", action="store_true",
                   help="Recompute each block during backward to save activation memory")
    p.add_argument("--checkpoint-layers", type=int, default=None,
                   help="Checkpoint only the first N layers and keep activations for the rest")
    p.add_argument("--pack", action="store_true",
                   help="Pack multiple sequences per row with block-diagonal attention and RoPE reset")
    p.add_argument("--dpo", action="store_true",
                   help="Train LoRA with DPO on prompt/chosen/rejected JSONL using one base model")
    p.add_argument("--beta", type=float, default=0.1,
                   help="DPO KL penalty coefficient (default 0.1)")
    p.add_argument("--chat-template", choices=CHAT_TEMPLATES, default="auto",
                   help="Chat template for messages JSONL (auto, chatml, llama3, llama2, plain)")
    p.add_argument("--diloco", help="Streaming DiLoCo coordinator URL (e.g. http://<coordinator-host>:7842)")
    p.add_argument("--diloco-sync-every", type=int, default=50,
                   help="Full LoRA synchronization cycle length in local optimizer steps")
    p.add_argument("--diloco-fragments", type=int, default=4,
                   help="Number of staggered fragments per Streaming DiLoCo cycle")
    p.add_argument("--diloco-alpha", type=float, default=0.5,
                   help="Blend weight when applying overlapped global fragment updates")
    p.add_argument("--diloco-quant", choices=("bf16", "fp32"), default="bf16",
                   help="Wire precision for Streaming DiLoCo fragment transfers")
    p.add_argument("--diloco-no-overlap", action="store_true",
                   help="Block training step until fragment sync finishes (for benchmarking)")
    p.add_argument("--diloco-token", help="Optional auth token for coordinator (or set SWAGE_DILOCO_TOKEN)")
    p.add_argument("--shard-index", type=int, default=-1,
                   help="Explicit worker shard index (default: auto-assigned by coordinator)")
    p.add_argument("--shard-count", type=int, default=0,
                   help="Explicit total shard count (default: auto-assigned by coordinator)")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--accumulate-steps", type=int, default=1, help="Microbatches per optimizer update")
    p.add_argument("--target-tokens-per-step", type=int, default=0,
                   help="Accumulate microbatches until reaching at least N supervised tokens per update")
    p.add_argument("--max-grad-norm", type=float, default=0., help="Clip the global gradient norm after accumulation")
    p.add_argument("--warmup-steps", type=int, default=0, help="Increase learning rate over these optimizer steps")
    p.add_argument("--decay-steps", type=int, default=0, help="After warmup, decay linearly to 10 percent of peak")
    p.add_argument("--checkpoint-every", type=int, default=0, help="Save progress every N optimizer updates")
    p.add_argument("--stop-after", type=int, default=0, help="Save and stop at this absolute optimizer step")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.01)
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
