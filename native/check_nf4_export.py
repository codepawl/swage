"""Reload a finished Wikipedia adapter and check loss on a second domain."""
import argparse
import json
from math import exp, fsum, isclose
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open

from decoder import Decoder, read_config
from long_nf4 import CONFIG, STEPS, evaluate, read_streams, resume
from quality import PackedText, REVISION
from report_long_nf4 import original_recipe
from weight_source import WeightSource, fingerprint

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def score(model, batches):
    losses = [model.run(x, y, train=False) for x, y in batches]
    loss = fsum(losses)/len(losses)
    return dict(loss=loss, perplexity=exp(loss), block_losses=losses)


def check(args):
    last = json.loads(args.segment.read_text(encoding="utf8"))
    source = WeightSource(args.base)
    manifest, streams = read_streams(args.data, args.base/"tokenizer.json")
    checkpoint = args.state/"last.safetensors"
    step, _ = resume(checkpoint, last["signature"])
    recipe = original_recipe(last["recipe"])
    if (step != STEPS or last["step"] != step or source.digest != recipe["base_sha256"]
            or manifest != recipe["corpus"] or recipe["config"] != CONFIG):
        raise ValueError("Use the original base, streams and final checkpoint")
    adapter = args.state/"final"/"adapter_model.safetensors"
    report = dict(signature=last["signature"], adapter_sha256=fingerprint(adapter), step=step,
                  dataset="UIT-VSFC-text", revision=REVISION, targets=8192, scores=[])
    config = read_config(args.base)
    for length, layers in ((4096, 4), (8192, 14)):
        settings = dict(CONFIG, host_layers=layers)
        dataset = PackedText(SimpleNamespace(length=length, seed=19, steps=1, vsfc=args.vsfc,
                                             base=args.base), config)
        with Decoder(config, 1, length, base=args.base, adapter=adapter, **settings) as model:
            with safe_open(checkpoint, framework="numpy") as state:
                for name in model.names:
                    np.testing.assert_array_equal(model.read(name), state.get_tensor(name))
            if length == 4096:
                test = evaluate(model, streams["test"])
                if not isclose(test["loss"], last["validation"][-1]["test"]["loss"], abs_tol=1e-5):
                    raise ValueError("Reloaded Wikipedia score differs from the final evaluation")
                report["reloaded_test"] = test
            trained = score(model, dataset.test)
            # Zero the LoRA branch in place to keep the base and attention implementation identical.
            for name in model.names:
                model.write(name, np.zeros_like(model.read(name)))
            original = score(model, dataset.test)
            report["scores"].append(dict(length=length, heldout_sha256=dataset.test_hash,
                                         base=original, adapted=trained,
                                         loss_delta=trained["loss"]-original["loss"]))
    source.verify(args.base)
    report["torch_imported"] = "torch" in sys.modules
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "state", "segment", "vsfc", "output"):
        parser.add_argument(key, type=Path)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("Use a fresh output file")
    result = check(options)
    options.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(result), flush=True)
