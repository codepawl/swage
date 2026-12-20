"""Check a matched NF4 comparison and print machine-readable metrics. Standard library only."""
import argparse
import json
from pathlib import Path
from math import ceil, isclose, isfinite
from bisect import bisect_left
from statistics import median
import sys

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def validate_scores(item, count):
    cm = item["confusion"]
    if (len(cm) != 3 or any(len(row) != 3 for row in cm)
            or any(type(v) is not int or v < 0 for row in cm for v in row)
            or sum(map(sum, cm)) != count or not isfinite(item["loss"])):
        raise ValueError("Invalid validation sample count, confusion matrix or loss")
    correct = sum(cm[i][i] for i in range(3))
    f1 = [2*cm[i][i] / max(1, sum(cm[i]) + sum(row[i] for row in cm)) for i in range(3)]
    if (not isclose(correct/count, item["accuracy"]) or not isclose(sum(f1)/3, item["macro_f1"])
            or not all(isclose(x, y) for x, y in zip(f1, item["f1"], strict=True))):
        raise ValueError("Score disagrees with confusion matrix")
    recall = [cm[i][i] / sum(row) if sum(row) else None for i, row in enumerate(cm)]
    return dict(correct=correct, accuracy=correct/count, loss=item["loss"], macro_f1=sum(f1)/3,
                f1=f1, recall=recall)


def summarize(reports):
    out = {}
    first = None
    for report in reports:
        engine = report["engine"]
        row = report["result"]
        if engine in out or row.get("error") or row["exit_code"] or not row["dedicated_peak_bytes"]:
            raise ValueError(f"{engine} needs one successful run with per-process memory measurements")
        if engine == "swage" and row["torch_imported"]:
            raise ValueError("Swage imported PyTorch")
        if "last_update_ms" in row:
            raise ValueError("Traced runs include profiler overhead")
        condition = {k: v for k, v in report.items() if k not in ("engine", "result")}
        condition.update({k: row[k] for k in ("initial_sha256", "batches_sha256", "projections",
                                              "trainable", "checkpointing")})
        if "source_sha256" in report:
            n = report["steps"]
            expected = (n*report["length"] - sum(i % 4 for i in range(n))
                        if report["dataset"] == "random" else n*report["batch"])
            if report["dataset"] == "UIT-VSFC-text":
                expected = n * report["length"]
                condition["heldout_sha256"] = row["heldout_sha256"]
                if (report["batch"] != 1 or not row["checkpointing"] or report["validation_size"]
                        or report["heldout_tokens"] != max(1, 8192//report["length"])*report["length"]
                        or len(row["heldout_sha256"]) != 64):
                    raise ValueError("Invalid packed-text test workload")
            if (row["labelled_tokens"] != expected or report["checkpoint_blocks"] != row["checkpointing"]
                    or report["warmup"] != 4 or not isclose(row["labelled_tokens_s"], expected/row["updates_s"])
                    or not isclose(row["first_update_s"], row["seconds"][0])):
                raise ValueError("Invalid supervision, timing or checkpoint policy")
            condition["labelled_tokens"] = expected
        if first is not None and condition != first:
            changed = [k for k in set(first) | set(condition) if first.get(k) != condition.get(k)]
            raise ValueError(f"{engine} has different settings or data in {sorted(changed)}")
        first = condition
        n, batch, length = report["steps"], report["batch"], report["length"]
        times = row["seconds"]
        if (len(times) != n or len(row["losses"]) != n or n < 5
                or not all(isfinite(t) and t > 0 for t in times)
                or not all(isfinite(v) for v in row["losses"])
                or not isclose(sum(times), row["updates_s"])
                or not isclose(batch*length/median(times[4:]), row["warm_tokens_s"])):
            raise ValueError(f"{engine} has invalid timings or losses")
        stats = dict(ready_s=row["ready_s"], updates_s=sum(times), wall_s=row["wall_s"],
                     median_step_ms=1000*median(times), p95_step_ms=1000*sorted(times)[ceil(.95*n)-1],
                     warm_tokens_s=row["warm_tokens_s"], mean_tokens_s=n*batch*length/sum(times),
                     examples_s=n*batch/sum(times), peak_gib=row["dedicated_peak_bytes"]/2**30,
                     mean_last_loss=sum(row["losses"][-64:])/min(64, n))
        if "source_sha256" in report:
            shared = row.get("shared_peak_bytes")
            stats.update(first_update_s=row["first_update_s"], model_load_s=row["model_load_s"],
                         tuning_s=row["tuning_s"], labelled_tokens_s=row["labelled_tokens_s"],
                         shared_peak_gib=shared/2**30 if shared is not None else None,
                         selected=row.get("attention", {}).get("selected"))
        if report.get("dataset") == "UIT-VSFC-text":
            scores = row["validation"]
            if ([v["step"] for v in scores] != [0, n] or
                    any(not isfinite(v["loss"]) or v["loss"] < 0 for v in scores)):
                raise ValueError("Missing or invalid packed-text losses")
            stats.update(initial_loss=scores[0]["loss"], final_loss=scores[1]["loss"])
        count = report["validation_size"]
        if count:
            valid = row["validation"]
            if [v["step"] for v in valid] != sorted({0, n//2, n, *range(256, n, 256)}):
                raise ValueError(f"{engine} has missing validation checkpoints")
            stats["validation"] = {v["step"]: validate_scores(v, count) for v in valid}
            stats["best_macro_f1_step"] = max(valid, key=lambda v: v["macro_f1"])["step"]
            stats["best_loss_step"] = min(valid, key=lambda v: v["loss"])["step"]
            if report.get("test_size"):
                key = report["select_by"]
                choose = max if key == "macro_f1" else min
                best = choose(valid[1:], key=lambda item: item[key])
                stats["test"] = {}
                for label, step in (("final", n), ("selected", best["step"])):
                    item = row["test"][label]
                    if item["step"] != step:
                        raise ValueError("Test checkpoint does not match validation selection")
                    stats["test"][label] = dict(step=step, **validate_scores(item, report["test_size"]))
        out[engine] = stats
    return {"settings": first, "metrics": out}


def packed_pairs(reports):
    """Compare matched long-text runs, keeping storage policy out of data matching."""
    groups = {}
    options = ("host_layers", "async_checkpoints", "host_embeddings", "host_checkpoints", "graph",
               "no_tune", "requested_backend", "stream_embeddings")
    policies = {}
    for report in reports:
        engine = report["engine"]
        if report.get("dataset") != "UIT-VSFC-text" or engine not in ("swage", "unsloth"):
            raise ValueError("Use packed text runs for swage and Unsloth")
        key = report["seed"], report["adapter_seed"]
        policy = {name: report[name] for name in options if name in report}
        if engine in policies and policies[engine] != policy:
            raise ValueError("Keep storage, attention and graph settings fixed across seeds")
        policies[engine] = policy
        groups.setdefault(key, []).append({k: v for k, v in report.items() if k not in options})

    common = None
    pairs = []
    for (seed, adapter), runs in sorted(groups.items()):
        if len(runs) != 2 or {run["engine"] for run in runs} != {"swage", "unsloth"}:
            raise ValueError("Provide one complete pair per seed and adapter seed")
        summary = summarize(runs)
        settings = summary["settings"]
        fixed = {k: v for k, v in settings.items() if k not in
                 ("seed", "adapter_seed", "batches_sha256", "initial_sha256")}
        if common is not None and common != fixed:
            raise ValueError("Compare the same workload, length and held-out tokens across seeds")
        common = fixed
        metrics = summary["metrics"]
        for run in runs:
            row = run["result"]
            peak = row["dedicated_peak_bytes"]
            warm = row["seconds"][4:]
            center = median(warm)
            metrics[run["engine"]].update(warm_step_mad_s=median(abs(t-center) for t in warm),
                                          warm_min_s=min(warm), warm_max_s=max(warm),
                                          host_end_bytes=row.get("host_working_set_bytes"),
                                          peak_bytes=peak, below_6gb=peak < 6_000_000_000,
                                          below_6gib=peak < 6*2**30,
                                          host_peak_bytes=row.get("host_peak_working_set_bytes"))
        candidate, baseline = metrics["swage"], metrics["unsloth"]
        pairs.append(dict(seed=seed, adapter_seed=adapter, metrics=metrics,
                          initial_sha256=settings["initial_sha256"], batches_sha256=settings["batches_sha256"],
                          warm_ratio=candidate["warm_tokens_s"]/baseline["warm_tokens_s"],
                          update_ratio=baseline["updates_s"]/candidate["updates_s"],
                          final_loss_delta=candidate["final_loss"]-baseline["final_loss"]))
    if not pairs:
        raise ValueError("No packed text pairs")
    return dict(settings=common, engine_settings=policies, pairs=pairs,
                median_warm_ratio=median(pair["warm_ratio"] for pair in pairs),
                median_update_ratio=median(pair["update_ratio"] for pair in pairs),
                max_abs_loss_delta=max(abs(pair["final_loss_delta"]) for pair in pairs))


def rotated(reports):
    """Validate each complete rotation, retaining the raw measurements per slot."""
    reports = list(reports)
    rounds = {}
    engines = ("swage", "torch", "unsloth")
    for report in reports:
        row = report["result"]
        number, slot = row.get("round"), row.get("slot")
        if not number or slot not in (1, 2, 3) or report["engine"] not in engines:
            raise ValueError("Every run needs a positive round, slot and known engine")
        if slot in rounds.setdefault(number, {}):
            raise ValueError("Duplicate slot")
        rounds[number][slot] = report
    if len(rounds) < 3 or sorted(rounds) != list(range(1, len(rounds)+1)):
        raise ValueError("Supply three or more consecutive rounds starting at one")
    positions = {k: set() for k in engines}
    trials, settings, versions, leaders = [], None, {}, []
    tied = False
    for number, by_slot in sorted(rounds.items()):
        if sorted(by_slot) != [1, 2, 3]:
            raise ValueError("Incomplete round")
        ordered = [by_slot[k] for k in (1, 2, 3)]
        summary = summarize(ordered)
        if settings is not None and summary["settings"] != settings:
            raise ValueError("Workload changed between rounds")
        settings = summary["settings"]
        if not settings.get("source_sha256") or not settings.get("labelled_tokens"):
            raise ValueError("Missing source hash or supervision")
        for slot, report in enumerate(ordered, 1):
            engine, row = report["engine"], report["result"]
            positions[engine].add(slot)
            version = {k: row.get(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "unsloth")}
            if version != versions.setdefault(engine, version):
                raise ValueError("Engine version changed between rounds")
            metrics = summary["metrics"][engine]
            trials.append(dict(round=number, slot=slot, engine=engine, **metrics))
        speeds = {e: summary["metrics"][e]["warm_tokens_s"] for e in engines}
        tied |= len(set(speeds.values())) < len(engines)
        leaders.append(sorted(engines, key=speeds.get, reverse=True))
    if any(len(x) != 3 for x in positions.values()):
        raise ValueError("Each engine must appear in all three slots")
    spread = {}
    for engine in engines:
        spread[engine] = {}
        for field in ("warm_tokens_s", "mean_tokens_s", "examples_s", "labelled_tokens_s",
                      "median_step_ms", "p95_step_ms", "peak_gib", "shared_peak_gib", "wall_s"):
            samples = [v[field] for v in trials if v["engine"] == engine and v[field] is not None]
            if samples:
                middle = median(samples)
                spread[engine][field] = dict(n=len(samples), min=min(samples), median=middle, max=max(samples),
                                            mad=median(abs(v-middle) for v in samples))
    enough = settings["steps"] - settings["warmup"] >= 30
    stable = not tied and all(order == leaders[0] for order in leaders)
    return dict(settings=settings, versions=versions, trials=trials, spread=spread, warm_orders=leaders,
                stable_order=stable, sufficient_steps=enough,
                warm_ranking=leaders[0] if enough and stable else None)


def gate_pairs(reports):
    """Summarize matched pairs without relaxing the three-engine workload checks."""
    runs = list(reports)
    if not runs or len(runs) % 2:
        raise ValueError("Supply one control and one experimental file per pair")
    settings = tile = None
    pairs = []
    for i in range(0, len(runs), 2):
        pair = {}
        for report in runs[i:i+2]:
            mode = report.get("experimental_gate", 0)
            if (report["engine"] != "swage" or mode not in (0, 64, 192) or mode in pair
                    or not report.get("source_sha256") or not report.get("no_tune")
                    or report.get("requested_backend") not in ("native", "cudnn", "cutlass")):
                raise ValueError("Mix only fixed, untuned Swage controls and fused gate runs")
            checked = summarize([report])
            common = checked["settings"]
            common.pop("experimental_gate", None)
            row = checked["metrics"]["swage"]
            if (row["selected"] != common["requested_backend"] or report["result"]["plans"]
                    or (settings is not None and settings != common)):
                raise ValueError("Workload or selected backend changed")
            settings = common
            pair[mode] = (row, report["result"]["losses"])
        size = max(pair)
        if 0 not in pair or tile not in (None, size):
            raise ValueError("Each pair needs one cuBLAS control and the same experimental tile")
        tile = size
        base, old = pair[0]
        test, new = pair[size]
        pairs.append(dict(control=base, fused=test,
                          update_time_saved_pct=100 * (1 - test["updates_s"]/base["updates_s"]),
                          dedicated_saved_gib=base["peak_gib"]-test["peak_gib"],
                          max_training_loss_gap=max(abs(a-b) for a, b in zip(old, new, strict=True))))
    return dict(settings=settings, tile=tile, pairs=pairs,
                median_update_time_saved_pct=median(p["update_time_saved_pct"] for p in pairs))


def diagnose(report):
    """Join slow steps to counter samples. Never trim timings or infer causation."""
    summarize([report])
    row = report["result"]
    times = row["seconds"]
    warmup = report["warmup"]
    usual = median(times[warmup:])
    starts = row.get("update_start_s")
    approximate = starts is None
    if approximate:
        if report["validation_size"] or report["dataset"] != "random":
            raise ValueError("Validation gaps require recorded step starts. Rerun with the current sampler.")
        from itertools import accumulate
        starts = list(accumulate(times[:-1], initial=row["ready_s"]))
    cpu = row.get("update_cpu_s", [None]*len(times))
    if (len(starts) != len(times) or len(cpu) != len(times)
            or any(not isfinite(t) or t < 0 for t in starts)
            or any(start+duration > following+1.e-5
                   for start, duration, following in zip(starts, times, starts[1:]))
            or starts[-1]+times[-1] > row["wall_s"]+.001):
        raise ValueError("Incomplete or overlapping step timeline")
    slow = []
    overlap = []
    telemetry = sorted(row.get("telemetry", ()), key=lambda t: t["elapsed_s"])
    offsets = [t["elapsed_s"] for t in telemetry]
    for i in range(len(times)):
        begin = starts[i]
        end = begin+times[i]
        samples = telemetry[bisect_left(offsets, begin):bisect_left(offsets, end)]
        # Relative outliers alone miss runs where the median itself is elevated.
        other = [t["other_engine_pct"] for t in samples if t.get("other_engine_pct") is not None]
        if len(other) >= 2 and median(other) >= 25:
            own = [t["worker_engine_pct"] for t in samples if t.get("worker_engine_pct") is not None]
            overlap.append(dict(step=i+1, seconds=times[i], samples=len(other), warmup=i < warmup,
                                other_median_pct=median(other), worker_median_pct=median(own) if own else None))
        if i < warmup or times[i] <= 2*usual:
            continue
        fields = {}
        for key in ("gpu_pct", "memory_pct", "sm_mhz", "temperature_c", "power_mw",
                    "worker_engine_pct", "other_engine_pct", "shared_bytes", "dedicated_bytes", "device_bytes"):
            values = [t[key] for t in samples if t.get(key) is not None]
            if values:
                fields[key] = dict(min=min(values), median=median(values), max=max(values))
        slow.append(dict(step=i+1, seconds=times[i], cpu_s=cpu[i], relative_to_median=times[i]/usual,
                         start_s=begin, end_s=end, samples=len(samples), counters=fields))
    return dict(engine=report["engine"], steps=len(times), length=report["length"], overlap=overlap,
                approximate_timeline=approximate, median_warm_s=usual, threshold_s=2*usual, slow=slow)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose", action="store_true", help="Inspect steps above twice the warm median")
    mode.add_argument("--gate-pairs", action="store_true", help="Compare consecutive control and gate pairs")
    mode.add_argument("--packed-pairs", action="store_true", help="Match swage and Unsloth packed text by seed")
    mode.add_argument("--rotated", action="store_true", help="Check multiple complete three-engine rounds")
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    analyze = rotated if args.rotated else gate_pairs if args.gate_pairs else summarize
    if args.packed_pairs:
        analyze = packed_pairs
    reports = [json.loads(path.read_text(encoding="utf8")) for path in args.results]
    output = [diagnose(r) for r in reports] if args.diagnose else analyze(reports)
    print(json.dumps(output, indent=2, allow_nan=False))
