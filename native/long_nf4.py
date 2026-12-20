"""Measure a resumable NF4 trajectory with fixed held-out streams on Windows."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
from safetensors import safe_open

from compare_sdpa import Monitor, run
from decoder import Decoder, read_config
from prepare_wiki import SIZES
from train_lm import checkpoint, restore
from weight_source import WeightSource, fingerprint

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LENGTH = 4096
STEPS = SIZES["train"] // LENGTH
CONFIG = dict(rank=4, bf16=True, flash=True, nf4=True, graph=False, seed=42, lr=1e-4, wd=0.01,
              checkpoint_blocks=True, host_layers=4, host_embeddings=True, async_checkpoints=True,
              activation_storage="bf16-host", backend="cudnn")


def read_streams(folder, tokenizer):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if manifest["targets"] != SIZES or manifest["tokenizer_sha256"] != fingerprint(tokenizer):
        raise ValueError("Token counts or tokenizer changed")
    data = {}
    for name, count in SIZES.items():
        path = folder / (name + ".i32")
        array = np.fromfile(path, dtype="<i4")
        if array.size != count + 1 or sha256(array.tobytes()).hexdigest() != manifest["split_sha256"][name]:
            raise ValueError(f"Invalid token stream {name}")
        data[name] = array
    return manifest, data


def batch(tokens, index):
    start = index * LENGTH
    window = tokens[None, start:start + LENGTH + 1]
    if window.shape[1] != LENGTH + 1:
        raise ValueError("Incomplete training window")
    return window[:, :-1], window[:, 1:]


def evaluate(model, tokens):
    losses = [model.run(*batch(tokens, i), train=False) for i in range((len(tokens)-1)//LENGTH)]
    loss = math.fsum(losses) / len(losses)
    return dict(loss=loss, perplexity=math.exp(loss), block_losses=losses)


def resume(path, signature):
    if not path.exists():
        return 0, []
    with safe_open(path, framework="numpy") as handle:
        metadata = handle.metadata()
    if metadata["signature"] != signature:
        raise ValueError("Checkpoint belongs to a different model, configuration or stream")
    step = int(metadata["step"])
    history = json.loads(metadata["history"])
    if step != len(history):
        raise ValueError("Checkpoint history does not match optimizer step")
    return step, history


def train(args, pipe, started):
    import psutil

    source = WeightSource(args.base)
    config = read_config(args.base)
    manifest, data = read_streams(args.data, args.base / "tokenizer.json")
    recipe = dict(base_sha256=source.digest, config=CONFIG, length=LENGTH, corpus=manifest)
    signature = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    path = args.state / "last.safetensors"
    start, history = resume(path, signature)
    if not 0 <= start < args.until <= STEPS:
        raise ValueError("Choose a later stop within the training stream")
    row = dict(recipe=recipe, signature=signature, start_step=start, step=args.until,
               labelled_tokens=(args.until-start)*LENGTH, validation=[], seconds=[], losses=[])
    monitor = Monitor()
    with Decoder(config, 1, LENGTH, base=args.base, step=start, _source=source, **CONFIG) as model:
        if start:
            restore(path, model)
        row["attention"] = model.attention
        row["init_s"] = perf_counter()-started

        def score():
            result = dict(step=model.step, valid=evaluate(model, data["valid"]))
            if model.step in (0, STEPS):
                result["test"] = evaluate(model, data["test"])
            row["validation"].append(result)
            print(json.dumps(result), flush=True)

        if not start:
            score()
        for index in range(start, args.until):
            before = perf_counter()
            loss = model.run(*batch(data["train"], index))
            duration = perf_counter()-before
            row["seconds"].append(duration)
            row["losses"].append(loss)
            update = dict(step=model.step, seconds=duration, loss=loss)
            history.append(update)
            pipe.send(dict(completed_update=update))
            print(json.dumps(update), flush=True)
            if model.step % 32 == 0 or model.step == args.until:
                checkpoint(path, model, signature, history)
        score()
        if model.step == STEPS:
            model.export(args.state / "final", config, "Qwen/Qwen2.5-7B")
        memory = psutil.Process().memory_info()
        row.update(live_bytes=monitor.used(), torch_imported="torch" in sys.modules,
                   host_peak_working_set_bytes=memory.peak_wset, host_working_set_bytes=memory.rss)
    return row


def worker(args, backend, pipe, started):
    try:
        pipe.send(train(args, pipe, started))
    except Exception:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "state", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--until", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.until <= STEPS or args.until % 32:
        parser.error("Use a fresh output and stop at a positive multiple of 32 up to 768")
    args.batch, args.length, args.max_shared_mib = 1, LENGTH, 4096
    args.state.mkdir(parents=True, exist_ok=True)
    monitor = Monitor()
    result = run(args, "swage", monitor, target=worker)
    result.pop("telemetry")
    result.update(gpu=monitor.name, model=args.base.name)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if "error" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
