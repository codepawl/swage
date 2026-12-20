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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    paths = parser.parse_args().results
    print(json.dumps(summarize(json.loads(p.read_text(encoding="utf8")) for p in paths),
                     indent=2, allow_nan=False))
