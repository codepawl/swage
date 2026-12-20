"""Check complete paired 8K runs and summarize timing, process memory and loss."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

from report_long_nf4 import check_score

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def timing(times, length):
    center = median(times)
    ordered = sorted(times)
    return dict(tokens_s=length*len(times)/math.fsum(times), updates_s=math.fsum(times),
                median_step_s=center, mad_s=median(abs(value-center) for value in times),
                p95_s=ordered[math.ceil(.95*len(times))-1], max_s=ordered[-1])


def trajectory(rows):
    previous = None
    times, warm, scores, activity = [], [], [], []
    first = rows[0]
    recipe = first["recipe"]
    length = recipe["length"]
    if (length, recipe["batch"], recipe["steps"]) != (8192, 1, 256):
        raise ValueError("Expected 256 batch-one updates at 8K")
    identity = {key: first[key] for key in ("recipe", "engine", "policy")}
    signature = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    for row in rows:
        if (any(row[key] != value for key, value in identity.items()) or row["signature"] != signature
                or row.get("error") or row["exit_code"] or not row["checkpointing"]
                or row["torch_imported"] != (row["engine"] == "unsloth")
                or any(row[key] != first[key] for key in ("gpu", "model", "initial_sha256", "projections", "trainable"))):
            raise ValueError("Incompatible engine, model, initialization or configuration")
        if (row["start_step"] != len(times) or row["step"] != len(times)+64
                or row["labelled_tokens"] != 64*length or row["previous_sha256"] != previous
                or len(row["checkpoint_sha256"]) != 64 or len(row["batches_sha256"]) != 64):
            raise ValueError("Invalid checkpoint chain or training cursor")
        previous = row["checkpoint_sha256"]
        if (any(len(row[key]) != 64 for key in ("seconds", "activity", "losses"))
                or not all(math.isfinite(v) and v > 0 for v in row["seconds"])
                or not all(math.isfinite(v) and v >= 0 for v in row["losses"])
                or not math.isclose(math.fsum(row["seconds"]), row["updates_s"])
                or row["wall_s"] < row["updates_s"]
                or any(not row[key] for key in ("dedicated_peak_bytes", "host_peak_working_set_bytes"))):
            raise ValueError("Incomplete or invalid measurements")
        expected = [row["step"]] if times else [0, row["step"]]
        if [item["step"] for item in row["validation"]] != expected:
            raise ValueError("Invalid evaluation schedule")
        for item in row["validation"]:
            check_score(item["valid"], 2)
            if item["step"] in (0, 256):
                check_score(item["test"], 4)
            elif "test" in item:
                raise ValueError("Unexpected intermediate test evaluation")
            scores.append(item)
        times.extend(row["seconds"])
        warm.extend(row["seconds"][4:])
        activity.extend(row["activity"])
    if len(times) != 256:
        raise ValueError("Incomplete trajectory")
    slowest = times.index(max(times))
    peaks = {key: max(row[key] for row in rows) for key in
             ("dedicated_peak_bytes", "shared_peak_bytes", "host_peak_working_set_bytes")}
    wall = math.fsum(row["wall_s"] for row in rows)
    return dict(**peaks, below_6gb_vram=peaks["dedicated_peak_bytes"] < 6_000_000_000,
                below_4gb_ram=peaks["host_peak_working_set_bytes"] < 4_000_000_000,
                updates=len(times), targets=len(times)*length, wall_s=wall, wall_tokens_s=len(times)*length/wall,
                all_steps=timing(times, length), warm=timing(warm, length),
                segment_tokens_s=[row["labelled_tokens"]/row["updates_s"] for row in rows],
                slowest_step=slowest+1, slowest_activity=activity[slowest],
                initial_test_loss=scores[0]["test"]["loss"], final_test_loss=scores[-1]["test"]["loss"],
                test_loss_change=scores[-1]["test"]["loss"]-scores[0]["test"]["loss"],
                validation=scores, policy=first["policy"])


def summarize(reports):
    groups = defaultdict(lambda: defaultdict(list))
    settings = None
    policies = {}
    for row in reports:
        recipe = row["recipe"]
        common = {k: v for k, v in recipe.items() if k not in ("seed", "adapter_seed", "order_sha256")}
        engine = row["engine"]
        if settings is not None and common != settings:
            raise ValueError("Different base, data or optimizer")
        settings = common
        raw_policy = row["policy"]
        if "seed" in raw_policy and raw_policy["seed"] != recipe["adapter_seed"]:
            raise ValueError("Policy seed does not match adapter seed")
        policy = {k: v for k, v in raw_policy.items() if k != "seed"}
        if policies.setdefault(engine, policy) != policy:
            raise ValueError("Different policies across seeds")
        groups[recipe["seed"], recipe["adapter_seed"]][engine].append(row)
    if len(groups) < 2 or any(len(set(values)) != len(groups) for values in zip(*groups)):
        raise ValueError("Use at least two distinct data and adapter seeds")
    pairs = []
    for (seed, adapter), methods in sorted(groups.items()):
        if set(methods) != {"swage", "unsloth"}:
            raise ValueError("Each seed needs a swage and an Unsloth trajectory")
        for rows in methods.values():
            rows.sort(key=lambda item: item["start_step"])
        metrics = {engine: trajectory(rows) for engine, rows in methods.items()}
        for left, right in zip(methods["swage"], methods["unsloth"], strict=True):
            if any(left[key] != right[key] for key in ("recipe", "gpu", "model", "initial_sha256",
                                                       "batches_sha256", "trainable", "projections")):
                raise ValueError("Mismatched training batches, adapters or hardware")
        native, reference = metrics["swage"], metrics["unsloth"]
        pairs.append(dict(seed=seed, adapter_seed=adapter, metrics=metrics,
                          speed_ratio=native["all_steps"]["tokens_s"]/reference["all_steps"]["tokens_s"],
                          wall_ratio=native["wall_tokens_s"]/reference["wall_tokens_s"],
                          test_loss_delta=native["final_test_loss"]-reference["final_test_loss"],
                          loss_change_delta=native["test_loss_change"]-reference["test_loss_change"]))
    return dict(settings=settings, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", type=Path, nargs="+")
    args = parser.parse_args()
    reports = (json.loads(path.read_text(encoding="utf8")) for path in args.segments)
    print(json.dumps(summarize(reports), allow_nan=False, indent=2))
