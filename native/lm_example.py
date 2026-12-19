"""Create a tiny text-formatting task for a local smoke test."""
import argparse
import json
import shutil
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def examples(folder):
    folder.mkdir(parents=True, exist_ok=False)
    words = "rain bird pine plum moss lake mint sail dune seed salt reed snow tide hill dawn".split()
    for split, subset in (("train", words[:12]), ("valid", words[12:])):
        with (folder / f"{split}.jsonl").open("w", encoding="utf8") as out:
            for word in subset:
                row = {"prompt": f"Uppercase the word.\nInput: {word}\nOutput:",
                       "completion": " " + word.upper()}
                print(json.dumps(row), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--tiny-from", type=Path, help="Create a small scratch config with this tokenizer")
    args = p.parse_args()
    examples(args.output)
    if args.tiny_from:
        cfg = json.loads((args.tiny_from / "config.json").read_text(encoding="utf8"))
        cfg.update(hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                   num_key_value_heads=2, intermediate_size=320, initializer_range=0.02)
        (args.output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
        shutil.copyfile(args.tiny_from / "tokenizer.json", args.output / "tokenizer.json")
