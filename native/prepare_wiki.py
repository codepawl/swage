"""Prepare disjoint, EOS-separated language modeling streams from a verified Wikipedia shard."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from weight_source import fingerprint

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SHARD = "ec53cc9899be9287b10785c794745eeef94b2df52970ba2ebd1808bfa8d1599a"
SIZES = {"train": 3_145_728, "valid": 16_384, "test": 32_768}


def streams(rows, tokenizer, eos, sizes):
    """Assign documents before packing. Drop duplicate page IDs and normalized text."""
    tokens = {split: [] for split in sizes}
    counts = dict.fromkeys(sizes, 0)
    seen_ids, seen_text = set(), set()
    for page_id, text in rows:
        clean = " ".join(text.split())
        digest = sha256(clean.encode()).digest()
        if not clean or page_id in seen_ids or digest in seen_text:
            continue
        seen_ids.add(page_id)
        seen_text.add(digest)
        bucket = int.from_bytes(sha256(str(page_id).encode()).digest()[:4], "little") % 100
        split = "test" if bucket < 8 else "valid" if bucket < 13 else "train"
        stream = tokens[split]
        if len(stream) > sizes[split]:
            continue
        ids = tokenizer.encode(text.strip(), add_special_tokens=False).ids
        # Prevent a single long article from dominating the held-out score.
        limit = 4095 if split == "train" else 511
        stream.extend(ids[:limit])
        stream.append(eos)
        counts[split] += 1
        if all(len(tokens[k]) > n for k, n in sizes.items()):
            return {k: np.asarray(tokens[k][:n+1], dtype="<i4") for k, n in sizes.items()}, counts
    raise ValueError("Too few distinct Wikipedia pages for the requested splits")


def articles(shard):
    import pyarrow.parquet as parquet
    # Sample shard positions without depending on row group layout.
    source = parquet.ParquetFile(shard)
    position = 0
    for batch in source.iter_batches(batch_size=512, columns=["id", "text"]):
        for index in range((-position) % 11, len(batch), 11):
            yield batch.column(0)[index].as_py(), batch.column(1)[index].as_py()
        position += len(batch)


def prepare(base, shard, output):
    if fingerprint(shard) != SHARD:
        raise ValueError("Expected the pinned 20231101.vi train-00000-of-00004.parquet")
    path = base / "tokenizer.json"
    config = json.loads((base / "config.json").read_text(encoding="utf8"))
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    arrays, pages = streams(articles(shard), tokenizer, config["eos_token_id"], SIZES)
    manifest = dict(dataset="wikimedia/wikipedia", subset="20231101.vi", revision=REVISION,
                    shard_sha256=SHARD, tokenizer_sha256=fingerprint(path), pages=pages,
                    targets=SIZES, split_sha256={k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()})
    output.mkdir(parents=True, exist_ok=False)
    for key, array in arrays.items():
        array.tofile(output / (key+".i32"))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    prepare(options.base, options.shard, options.output)
