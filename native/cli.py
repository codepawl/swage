"""Train and fine-tune language models with native CUDA."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

from .decoder import Decoder, _lib, _check
from .hub import download_model, fetch_config
from .memory_plan import plan
from .train_lm import fit, parser


def doctor():
    identity = (ct.c_int * 9)()
    library = _lib()
    _check(library.lm_identity(identity))
    config = dict(model_type="llama", tie_word_embeddings=True, hidden_act="silu", hidden_size=128,
                  num_attention_heads=2, num_key_value_heads=1, intermediate_size=192, num_hidden_layers=2,
                  vocab_size=32, rms_norm_eps=1.e-5, max_position_embeddings=32)
    with Decoder(config, 1, 8, rank=4, nf4=True, flash=True, bf16=True, backend="native") as model:
        tokens = np.arange(8).reshape(1, 8)
        loss = model.update([(tokens, tokens+1)])
        return dict(ok=True, architecture=f"sm_{identity[7]}", runtime=identity[5], driver=identity[4],
                    vendor_build=bool(library.lm_has_vendor()), step=model.step, loss=loss,
                    nf4_projections=model.nf4_count, torch_imported="torch" in sys.modules)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
    args = sys.argv[1:]
    if args[:1] == ["train"]:
        options = parser().parse_args(args[1:])
        try:
            fit(options)
        except (ValueError, RuntimeError, OSError, FloatingPointError, KeyError) as error:
            print(json.dumps(dict(ok=False, error=str(error))), file=sys.stderr)
            return 1
        return 0
    command = argparse.ArgumentParser(description=__doc__)
    commands = command.add_subparsers(dest="action", required=True)
    commands.add_parser("doctor", help="Run one NF4 update and print a JSON report")
    download = commands.add_parser("download", help="Download and cache a HuggingFace safetensors model")
    download.add_argument("repo_id", help="HuggingFace repo ID such as Qwen/Qwen2.5-7B")
    download.add_argument("--revision", default="main", help="Branch, tag, or commit SHA")
    download.add_argument("--cache-dir", type=Path, help="Override the model cache directory")
    download.add_argument("--output", type=Path, help="Download directly into this directory")
    commands.add_parser("train", help="Train a local decoder or HuggingFace repo ID. See swage-cuda train --help")
    estimate = commands.add_parser("plan", help="Estimate NF4 memory for a local model config or HuggingFace repo ID")
    estimate.add_argument("base")
    estimate.add_argument("--revision", help="HuggingFace revision or commit SHA when base is a repo ID")
    estimate.add_argument("--cache-dir", type=Path, help="Override the model cache directory")
    estimate.add_argument("--batch", type=int, default=1)
    estimate.add_argument("--length", type=int, default=2048)
    estimate.add_argument("--rank", type=int, default=4)
    estimate.add_argument("--targets", help="Comma-separated LoRA targets or preset (qv, attn, mlp, all)")
    estimate.add_argument("--host-layers", type=int, default=0, help="Prefetch NF4 codes from RAM for the first N blocks")
    estimate.add_argument("--async-checkpoints", action="store_true", help="Overlap host checkpoint copies with compute")
    estimate.add_argument("--host-embeddings", action="store_true")
    estimate.add_argument("--stream-embeddings", action="store_true", help="Read BF16 input rows from the shard")
    estimate.add_argument("--host-checkpoints", action="store_true", help="Estimate bf16-host checkpoint storage")
    estimate.add_argument("--accumulate-steps", type=int, default=1)
    estimate.add_argument("--reserve-mib", type=int, default=512)
    options = vars(command.parse_args(args))
    try:
        action = options.pop("action")
        if action == "doctor":
            report = doctor()
        elif action == "download":
            result = download_model(**options)
            report = dict(ok=True, **result)
        else:
            revision = options.pop("revision")
            cache_dir = options.pop("cache_dir")
            config = fetch_config(options.pop("base"), revision=revision, cache_dir=cache_dir)
            report = plan(config, **options)
        print(json.dumps(report, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, FloatingPointError) as error:
        print(json.dumps(dict(ok=False, error=str(error))), file=sys.stderr)
        return 1
    return 0
