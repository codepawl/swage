"""Compare the experimental gate to a dense oracle and native staged BF16 updates."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from decoder import Decoder, _check


def error(actual, expected):
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    return dict(relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30)),
                max_abs=float(np.max(np.abs(a-b))))


def probe(model, x, gradient):
    lib = model._lib
    lib.lm_gate_probe.argtypes = [ct.c_void_p]*3 + [ct.c_int, ct.c_size_t, ct.c_size_t]
    lib.lm_gate_probe.restype = ct.c_char_p
    x = np.ascontiguousarray(x, dtype=bfloat16)
    result = np.empty((len(x), model.dims[2] if gradient else 2*model.dims[5]),
                      np.float32 if gradient else bfloat16)
    _check(lib.lm_gate_probe(model._handle(), x.ctypes.data, result.ctypes.data,
                             gradient, x.nbytes, result.nbytes))
    return result.astype(np.float32)


def compare(checkpoint, tile):
    cfg = dict(model_type="qwen2", hidden_size=256, num_attention_heads=4, num_key_value_heads=2,
               intermediate_size=384, tie_word_embeddings=False, vocab_size=512, hidden_act="silu",
               num_hidden_layers=2, max_position_embeddings=128, rms_norm_eps=1.e-6)
    opts = dict(rank=4, bf16=True, nf4=True, flash=True, checkpoint_blocks=checkpoint, backend="native")
    rng = np.random.default_rng(19)
    batch = 3 if tile == 192 else 2
    with (Decoder(cfg, batch, 64, **opts) as control,
          Decoder(cfg, batch, 64, experimental_gate=tile, **opts) as candidate):
        w = np.vstack([candidate.read(f"model.layers.0.mlp.{name}_proj.weight")
                       for name in ("gate", "up")])
        x = rng.standard_normal((batch*64, w.shape[1])).astype(bfloat16)
        dy = rng.standard_normal((batch*64, w.shape[0])).astype(bfloat16)
        y = (x.astype(np.float32) @ w.T).astype(bfloat16).astype(np.float32)
        dx = dy.astype(np.float32) @ w
        result = dict(tile=tile, checkpoint=checkpoint, forward=error(probe(candidate, x, False), y),
                      input_gradient=error(probe(candidate, dy, True), dx), updates=[])
        previous_m = [model.read(-1) for model in (control, candidate)]
        for i in range(8):
            ids = rng.integers(0, 512, (batch, 65))
            labels = ids[:, 1:].copy()
            labels[:, :i] = -100
            metrics = []
            for j, model in enumerate((control, candidate)):
                loss, logits = model.run(ids[:, :-1], labels, last_logits=True)
                m = model.read(-1)
                # AdamW in this decoder has no clipping and applies decoupled decay.
                grad = (m - np.float32(.9)*previous_m[j])/np.float32(.1)
                previous_m[j] = m
                metrics.append(dict(loss=loss, logits=logits, adapter_gradient=grad, m=m,
                                    v=model.read(-2), adapter=np.concatenate([model.read(k).ravel()
                                                                            for k in model.names])))
            a, b = metrics
            result["updates"].append(dict(reference=a["loss"], fused=b["loss"],
                                          **{k: error(b[k], a[k]) for k in a if k != "loss"}))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    limits = dict(forward=.005, input_gradient=.00001, loss=.01, adapter_gradient=.02,
                  logits=.01, adapter=.01, m=.02, v=.02)
    tests = [compare(flag, tile) for tile in (64, 192) for flag in (False, True)]
    passed = True
    for test in tests:
        for name in ("forward", "input_gradient"):
            passed &= test[name]["relative_l2"] <= limits[name]
        for row in test["updates"]:
            passed &= abs(row["reference"]-row["fused"]) <= limits["loss"]
            for name in ("adapter_gradient", "logits", "adapter", "m", "v"):
                passed &= row[name]["relative_l2"] <= limits[name]
    with args.output.open("x", encoding="utf8") as out:
        json.dump(dict(passed=passed, limits=limits, tests=tests), out, indent=2, allow_nan=False)
        out.write("\n")
    print("Gate checks passed" if passed else "Gate checks failed")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
