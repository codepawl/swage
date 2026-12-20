"""Check a matched NF4 comparison and print machine-readable metrics. Standard library only."""
import argparse
import json
from pathlib import Path
from math import ceil, isclose, isfinite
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
        count = report["validation_size"]
        if count:
            valid = row["validation"]
            if [v["step"] for v in valid] != sorted({0, n//2, n, *range(256, n, 256)}):
                raise ValueError(f"{engine} has missing validation checkpoints")
            stats["validation"] = {v["step"]: validate_scores(v, count) for v in valid}
            stats["best_macro_f1_step"] = max(valid, key=lambda v: v["macro_f1"])["step"]
            stats["best_loss_step"] = min(valid, key=lambda v: v["loss"])["step"]
        out[engine] = stats
    return {"settings": first, "metrics": out}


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate-pairs", action="store_true", help="Compare consecutive control and gate pairs")
    mode.add_argument("--rotated", action="store_true", help="Check multiple complete three-engine rounds")
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    analyze = rotated if args.rotated else gate_pairs if args.gate_pairs else summarize
    print(json.dumps(analyze(json.loads(p.read_text(encoding="utf8")) for p in args.results),
                     indent=2, allow_nan=False))
