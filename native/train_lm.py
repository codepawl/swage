"""Train a native causal decoder on text or prompt/completion JSONL."""
import argparse
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from kernel_cache import default_directory
from decoder import (ACTIVATION_STORAGE, BACKENDS, Decoder, attention_budget, read_config, shape,
                     validate_gate, validate_storage)
from weight_source import WeightSource, fingerprints


def records(path, tokenizer, eos, length):
    """Shift exactly once. The last input of a chunk predicts the next chunk's first token."""
    rows = []
    with path.open(encoding="utf-8-sig") as src:
        for line, raw in enumerate(src, 1):
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path.name}:{line}")
            if set(row) == {"text"} and isinstance(row["text"], str):
                ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
                if not ids:
                    raise ValueError(f"Empty text at line {line}")
                start = 0
            elif set(row) == {"prompt", "completion"} and all(isinstance(s, str) for s in row.values()):
                prompt, answer = [tokenizer.encode(row[k], add_special_tokens=False).ids
                                  for k in ("prompt", "completion")]
                if not prompt or not answer or len(prompt) + len(answer) > length:
                    raise ValueError(f"Empty or oversized pair at line {line}. Check --length.")
                ids, start = prompt + answer, len(prompt) - 1
            else:
                raise ValueError(f"Expected text or prompt and completion at {path.name}:{line}")
            ids.append(eos)
            for begin in range(0, len(ids) - 1, length):
                chunk = ids[begin:begin + length + 1]
                x, y = chunk[:-1], chunk[1:]
                y[:start] = [-100] * start
                rows.append((x, y))
    if not rows:
        raise ValueError(f"Empty dataset {path.name}")
    return rows


def batches(rows, batch, length, order):
    for begin in range(0, len(order), batch):
        x = np.zeros((batch, length), np.int32)
        y = np.full_like(x, -100)
        for i, idx in enumerate(order[begin:begin + batch]):
            tokens, labels = rows[idx]
            x[i, :len(tokens)], y[i, :len(labels)] = tokens, labels
        yield x, y


def epoch(model, rows, order, train):
    total, count = 0., 0
    for x, y in batches(rows, *model.dims[:2], order):
        n = int(np.count_nonzero(y != -100))
        total += n * model.run(x, y, train=train)
        count += n
    return total / count


def checkpoint(path, engine, signature, history):
    meta = {"signature": signature, "step": str(engine.step), "history": json.dumps(history)}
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
    cfg = read_config(a.base)
    dims = shape(cfg, a.batch, a.length, a.rank)
    validate_gate(a.experimental_gate, a.nf4, a.host_embeddings, a.batch * a.length, dims[5])
    validate_storage(a.activation_storage, a.bf16, a.flash, a.rank, a.checkpoint_blocks, dims[-1])
    if a.flash and dims[2] // dims[3] not in ((64, 128) if a.bf16 else (64,)):
        raise ValueError("Flash attention requires head dimension 64 or BF16 with dimension 128")
    eos = cfg["eos_token_id"]
    if type(eos) is not int or not 0 <= eos < cfg["vocab_size"]:
        raise ValueError("Expected one EOS token ID")
    tokenizer = Tokenizer.from_file(str(a.base / "tokenizer.json"))
    if max(tokenizer.get_vocab().values()) >= cfg["vocab_size"]:
        raise ValueError("Tokenizer emits IDs outside the model vocabulary")
    tokenizer.no_truncation()
    tokenizer.no_padding()
    train, valid = [records(p, tokenizer, eos, a.length) for p in (a.train, a.valid)]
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
    # Host and GPU keep identical precision, so either can resume the other.
    if a.activation_storage == "bf16":
        sig["activation_storage"] = "bf16"
    signature = json.dumps(sig, sort_keys=True)
    path = a.output / "last.safetensors"
    step, history = 0, []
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
            if a.epochs <= len(history):
                raise ValueError("Increase total epochs to resume")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
    with Decoder(cfg, a.batch, a.length, base=None if a.scratch else a.base, rank=a.rank,
                 lr=a.lr, wd=a.wd, graph=not a.no_graph, step=step, seed=a.seed,
                 bf16=a.bf16, flash=a.flash, nf4=a.nf4, host_embeddings=a.host_embeddings,
                 experimental_gate=a.experimental_gate, checkpoint_blocks=a.checkpoint_blocks,
                 backend=a.backend, workspace_mib=workspace,
                 activation_storage=a.activation_storage, kernel_cache=a.kernel_cache,
                 nf4_cache=a.nf4_cache, _source=source) as engine:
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
        before = epoch(engine, valid, range(len(valid)), False)
        print(json.dumps(dict(step=step, trainable=engine.count, initial_valid_loss=before)), flush=True)
        best = min((r["valid_loss"] for r in history), default=math.inf)
        for i in range(len(history) + 1, a.epochs + 1):
            order = np.random.default_rng([a.seed, i]).permutation(len(train))
            loss = epoch(engine, train, order, True)
            val = epoch(engine, valid, range(len(valid)), False)
            if val < best:
                engine.export(a.output / "best", cfg, a.base_id or a.base.name)
                if not a.rank:
                    shutil.copyfile(a.base / "tokenizer.json", a.output / "best/tokenizer.json")
                best = val
            row = dict(epoch=i, step=engine.step, train_loss=loss, valid_loss=val, best_loss=best)
            if a.nf4:
                row.update(nf4=True, nf4_count=engine.nf4_count, host_embeddings=a.host_embeddings)
                if a.experimental_gate:
                    row["experimental_gate"] = a.experimental_gate
            if a.bf16 or a.flash:
                row.update(bf16=a.bf16, flash=a.flash, tune=a.tune)
            if engine.attention:
                row.update(attention=engine.attention, activation_storage=a.activation_storage,
                           buffer_bytes=engine.buffer_bytes, profile=engine.profile)
            history.append(row)
            checkpoint(path, engine, signature, history)
            tmp = a.output / "metrics.tmp"
            tmp.write_text(json.dumps(history, indent=2), encoding="utf8")
            tmp.replace(a.output / "metrics.json")
            print(json.dumps(row), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "valid", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--scratch", action="store_true", help="Initialize all parameters from the seed")
    p.add_argument("--host-embeddings", action="store_true", help="Keep untied NF4 input embeddings in host RAM")
    p.add_argument("--experimental-gate", type=int, choices=(64, 192), default=0,
                   help="Opt in to fused NF4 gate/up tiles with an experimental build")
    p.add_argument("--nf4-cache", type=Path, help="Cache packed projections in a private local directory")
    p.add_argument("--nf4", action="store_true", help="Quantize frozen projections to NF4-64 and enable BF16 flash LoRA")
    p.add_argument("--rank", type=int, default=0, help="Positive rank enables LoRA on Q and V")
    p.add_argument("--base-id", help="Base identifier for the exported adapter metadata")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bf16", action="store_true", help="BF16 matrix products with FP32 accumulation")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--kernel-cache", type=Path, default=default_directory(),
                       help="Local attention and GEMM tuning directory for BF16 LoRA")
    cache.add_argument("--no-kernel-cache", dest="kernel_cache", action="store_const", const=None,
                       help="Profile from scratch without reading or writing tuning hints")
    p.add_argument("--tune", action="store_true", help="Profile cuBLASLt kernels once before BF16 LoRA")
    p.add_argument("--flash", action="store_true", help="Tiled causal attention for head dimension 64 or BF16 with dimension 128")
    p.add_argument("--backend", choices=BACKENDS, default="auto",
                   help="BF16 Flash training backend. Auto profiles the installed kernels")
    p.add_argument("--workspace-mib", type=int, help="Set a hard limit for the SDPA workspace in MiB")
    p.add_argument("--activation-storage", choices=ACTIVATION_STORAGE, default="gpu",
                   help="Block residuals for BF16 Flash LoRA. FP32 on GPU (default), pinned host RAM or BF16 on GPU")
    p.add_argument("--checkpoint-blocks", action="store_true",
                   help="Recompute each block during backward to save activation memory")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.01)
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
