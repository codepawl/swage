"""Run a matched, resumable 8K Wikipedia segment with swage or Unsloth."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import traceback

import numpy as np

from compare_nf4 import reference
from compare_sdpa import Monitor, run
from decoder import Decoder, read_config
from long_nf4 import CONFIG, read_streams, resume
from quality import PackedText
from train_lm import checkpoint, restore
from weight_source import WeightSource, fingerprint

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LENGTH = 8192
TOTAL = 256
SEGMENT = 64


def window(tokens, index):
    offset = index*LENGTH
    part = tokens[None, offset:offset+LENGTH+1].astype(np.int64)
    if part.size != LENGTH+1:
        raise ValueError("Missing next-token target")
    return part[:, :-1], part[:, 1:]


def prepare(args):
    source = WeightSource(args.base)
    manifest, data = read_streams(args.data, args.base/"tokenizer.json")
    manifest["text_encoder_file_sha256"] = manifest.pop("tokenizer_sha256")
    # Shuffle complete windows. Keep the same train content across seeds.
    order = np.random.default_rng(args.seed).permutation(TOTAL)
    recipe = dict(base_sha256=source.digest, corpus=manifest, seed=args.seed,
                  adapter_seed=args.adapter_seed, length=LENGTH, steps=TOTAL, batch=1,
                  rank=4, alpha=4, targets=["q_proj", "v_proj"], quantization="NF4-64",
                  optimizer="AdamW", lr=1e-4, weight_decay=.01, bf16=True,
                  order_sha256=sha256(order.astype("<i4").tobytes()).hexdigest())
    return source, recipe, data, order


def score(model, torch, tokens):
    blocks = (window(tokens, index) for index in range((len(tokens)-1)//LENGTH))
    losses = PackedText.block_losses(model, blocks, torch)
    loss = math.fsum(losses)/len(losses)
    if not math.isfinite(loss):
        raise ValueError("Invalid evaluation")
    return dict(loss=loss, perplexity=math.exp(loss), block_losses=losses)


def save_reference(path, torch, params, optimizer, signature, step):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(signature=signature, step=step, names=list(params),
                    adapters={name: value.detach() for name, value in params.items()},
                    optimizer=optimizer.state_dict()), temporary)
    temporary.replace(path)


def load_reference(path, torch, params, optimizer, signature, start):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["signature"] != signature or state["step"] != start or state["names"] != list(params)
            or len(state["optimizer"]["state"]) != len(params)
            or any(float(item["step"]) != start for item in state["optimizer"]["state"].values())):
        raise ValueError("Incompatible reference checkpoint")
    with torch.no_grad():
        for name, value in params.items():
            value.copy_(state["adapters"][name])
    optimizer.load_state_dict(state["optimizer"])


def train(args, engine, pipe, started):
    import psutil

    source, recipe, data, order = prepare(args)
    config = read_config(args.base)
    stop, start = args.until, args.until-SEGMENT
    policy = {} if engine == "unsloth" else dict(CONFIG, seed=args.adapter_seed, host_layers=args.host_layers)
    if args.stream_embeddings:
        policy["stream_embeddings"] = True
    identity = dict(engine=engine, recipe=recipe, policy=policy)
    signature = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    suffix = ".pt" if engine == "unsloth" else ".safetensors"
    previous = args.state / (str(start)+suffix)
    target = args.state / (str(stop)+suffix)
    if target.exists():
        raise ValueError("Checkpoint already exists")
    row = dict(**identity, signature=signature, start_step=start, step=stop, validation=[],
               labelled_tokens=SEGMENT*LENGTH, seconds=[], losses=[], update_start_s=[],
               previous_sha256=fingerprint(previous) if start else None)
    monitor = Monitor()
    if engine == "unsloth":
        model, update, torch, optimizer, params = reference(args, engine, config, row, with_optimizer=True)
        if start:
            load_reference(previous, torch, params, optimizer, signature, start)
    else:
        torch = None
        model = Decoder(config, 1, LENGTH, base=args.base, step=start, _source=source, **policy)
        update = model.run
        digest = sha256()
        for name in model.names:
            digest.update(model.read(name).tobytes())
        row.update(initial_sha256=digest.hexdigest(), trainable=model.count, projections=model.nf4_count,
                   attention=model.attention, buffer_bytes=model.buffer_bytes, checkpointing=True)
        history = []
        if start:
            saved, history = resume(previous, signature)
            if saved != start:
                raise ValueError("Unexpected checkpoint step")
            restore(previous, model)

    def evaluate(step):
        sample = dict(step=step, valid=score(model, torch, data["valid"]))
        if step in (0, TOTAL):
            sample["test"] = score(model, torch, data["test"])
        row["validation"].append(sample)
        print(json.dumps(sample), flush=True)

    source.verify(args.base)
    row["init_s"] = perf_counter()-started
    if not start:
        evaluate(0)
    digest = sha256()
    for index in range(start, stop):
        x, y = window(data["train"], order[index])
        digest.update(x.tobytes())
        digest.update(y.tobytes())
        begin = perf_counter()
        value = update(x, y)
        if torch:
            torch.cuda.synchronize()
        elapsed = perf_counter()-begin
        if not math.isfinite(value):
            raise ValueError("Invalid training loss")
        row["seconds"].append(elapsed)
        row["update_start_s"].append(begin-started)
        row["losses"].append(value)
        record = dict(step=index+1, seconds=elapsed, loss=value)
        if not torch:
            history.append(record)
        print(json.dumps(record), flush=True)
        pipe.send(dict(completed_update=record))
    row["batches_sha256"] = digest.hexdigest()
    evaluate(stop)
    if torch:
        save_reference(target, torch, params, optimizer, signature, stop)
    else:
        checkpoint(target, model, signature, history)
        if stop == TOTAL:
            model.export(args.state / "final", config, "Qwen/Qwen2.5-7B")
    memory = psutil.Process().memory_info()
    row.update(checkpoint_sha256=fingerprint(target), live_bytes=monitor.used(),
               host_peak_working_set_bytes=memory.peak_wset, host_working_set_bytes=memory.rss,
               torch_imported="torch" in sys.modules)
    if not torch:
        model.close()
    return row


def worker(args, engine, pipe, started):
    try:
        pipe.send(train(args, engine, pipe, started))
    except Exception:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "state", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--engine", choices=("swage", "unsloth"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--adapter-seed", type=int, required=True)
    parser.add_argument("--until", type=int, choices=range(SEGMENT, TOTAL+1, SEGMENT), required=True)
    parser.add_argument("--host-layers", type=int, default=12)
    parser.add_argument("--stream-embeddings", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or (args.engine != "swage" and args.stream_embeddings):
        parser.error("Use a fresh result path and swage-only streaming options")
    args.batch, args.length, args.capacity = 1, LENGTH, True
    args.max_shared_mib = 4096 if args.engine == "swage" else 2048
    args.state.mkdir(parents=True, exist_ok=True)
    monitor = Monitor()
    result = run(args, args.engine, monitor, target=worker)
    samples = result.pop("telemetry")
    if "error" not in result:
        result["activity"] = []
        for start, duration in zip(result["update_start_s"], result["seconds"], strict=True):
            group = [sample for sample in samples if start <= sample["elapsed_s"] < start+duration]
            stats = {}
            for key in ("other_engine_pct", "sm_mhz", "gpu_pct"):
                values = [sample[key] for sample in group if sample.get(key) is not None]
                stats[key] = median(values) if values else None
            result["activity"].append(stats)
    result.update(gpu=monitor.name, model=args.base.name)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if "error" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
