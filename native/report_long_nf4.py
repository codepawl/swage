"""Verify consecutive segments and compare the first and last held-out evaluations."""
import argparse
from hashlib import sha256
import json
from math import ceil, exp, fsum, isclose, isfinite
from pathlib import Path
from statistics import median
import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check_score(score, blocks):
    values = score["block_losses"]
    if (len(values) != blocks or not all(isfinite(v) and v >= 0 for v in values)
            or not isclose(fsum(values)/blocks, score["loss"])
            or not isclose(exp(score["loss"]), score["perplexity"])):
        raise ValueError("Incomplete held-out score")


def original_recipe(recipe):
    # Published metrics label the tokenizer file digest explicitly. Recover
    # the original manifest field for comparison with checkpoint metadata.
    corpus = dict(recipe["corpus"])
    if "text_encoder_file_sha256" in corpus:
        if "tokenizer_sha256" in corpus:
            raise ValueError("Ambiguous text encoder digest")
        corpus["tokenizer_sha256"] = corpus.pop("text_encoder_file_sha256")
    return dict(recipe, corpus=corpus)


def summarize(segments):
    segments = sorted(segments, key=lambda row: row["start_step"])
    if not segments:
        raise ValueError("Provide at least one measured segment")
    recipe = segments[0]["recipe"]
    original = original_recipe(recipe)
    signature = sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    targets = recipe["corpus"]["targets"]
    length = recipe["length"]
    if length <= 0 or any(count <= 0 or count % length for count in targets.values()):
        raise ValueError("Incomplete blocks in the stream")
    total = targets["train"] // length
    cursor = 0
    times, evaluations = [], []
    for row in segments:
        if (row["signature"] != signature or row["recipe"] != recipe or row["torch_imported"]
                or row["gpu"] != segments[0]["gpu"] or row["exit_code"] or "error" in row):
            raise ValueError("Experiment identity or worker status changed")
        count = row["step"] - cursor
        if (row["start_step"] != cursor or count <= 0 or count*length != row["labelled_tokens"]
                or row["step"] > total or count != len(row["seconds"]) or count != len(row["losses"])
                or not all(isfinite(t) and t > 0 for t in row["seconds"])
                or not all(isfinite(loss) and loss >= 0 for loss in row["losses"])
                or not isclose(fsum(row["seconds"]), row["updates_s"])):
            raise ValueError("Missing, invalid or repeated training updates")
        times.extend(row["seconds"])
        expected = [row["step"]] if cursor else [0, row["step"]]
        if [sample["step"] for sample in row["validation"]] != expected:
            raise ValueError("Invalid evaluation steps")
        for sample in row["validation"]:
            check_score(sample["valid"], targets["valid"]//length)
            if sample["step"] in (0, total):
                check_score(sample["test"], targets["test"]//length)
            elif "test" in sample:
                raise ValueError("Unexpected test evaluation during training")
            evaluations.append(sample)
        cursor = row["step"]
    if cursor != total:
        raise ValueError("Training stream unfinished")
    initial, final = (sample["test"]["block_losses"] for sample in (evaluations[0], evaluations[-1]))
    changes = [after-before for before, after in zip(initial, final, strict=True)]
    center = median(times)
    peaks = {key: max(row[key] for row in segments) for key in
             ("dedicated_peak_bytes", "shared_peak_bytes", "host_peak_working_set_bytes")}
    return dict(recipe=recipe, signature=signature, gpu=segments[0]["gpu"], steps=total,
                labelled_tokens=total*length, segments=len(segments), **peaks,
                updates_s=fsum(times), update_tokens_s=total*length/fsum(times),
                wall_s=fsum(row["wall_s"] for row in segments), median_step_s=center,
                step_mad_s=median(abs(t-center) for t in times), max_step_s=max(times),
                p95_step_s=sorted(times)[ceil(.95*total)-1], validation=evaluations,
                test_block_loss_delta=changes, improved_test_blocks=sum(delta < 0 for delta in changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    paths = parser.parse_args().results
    print(json.dumps(summarize(json.loads(path.read_text(encoding="utf8")) for path in paths),
                     indent=2, allow_nan=False))
