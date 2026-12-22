"""Train and fine-tune language models with native CUDA."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np

from .decoder import Decoder, _lib, _check
from .diloco import serve_coordinator
from .generate import generate_text
from .hub import download_model, fetch_config
from .memory_plan import auto_fit, plan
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
    coord = commands.add_parser("coordinator", help="Run a Streaming DiLoCo coordinator over LAN or Tailscale")
    coord.add_argument("--bind", default="127.0.0.1:7842", help="host:port address to listen on")
    coord.add_argument("--workers", type=int, default=1, help="Expected worker count for auto data sharding")
    coord.add_argument("--fragments", type=int, default=4, help="Number of LoRA fragments for staggered streaming sync")
    coord.add_argument("--outer-lr", type=float, default=0.7, help="Outer Nesterov learning rate")
    coord.add_argument("--outer-momentum", type=float, default=0.9, help="Outer Nesterov momentum coefficient")
    coord.add_argument("--quorum", type=int, default=1, help="Workers aggregated per fragment round (1 = fully async)")
    coord.add_argument("--staleness-decay", type=float, default=0.0, help="Staleness weight decay factor")
    coord.add_argument("--token", help="Optional shared auth token (or set SWAGE_DILOCO_TOKEN)")
    gen = commands.add_parser("generate", help="Generate text from a base model or LoRA adapter without PyTorch")
    gen.add_argument("base", help="Local model directory or HuggingFace repo ID")
    gen.add_argument("prompt", help="Input prompt text")
    gen.add_argument("--adapter", type=Path, help="Optional LoRA adapter directory or safetensors file")
    gen.add_argument("--revision", help="HuggingFace revision or commit SHA when base is a repo ID")
    gen.add_argument("--cache-dir", type=Path, help="Override the model cache directory")
    gen.add_argument("--max-new-tokens", type=int, default=64)
    gen.add_argument("--length", type=int, help="Fixed context length for inference")
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--top-k", type=int, default=40)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--nf4", action="store_true")
    gen.add_argument("--quantize-lm-head", action="store_true",
                     help="Quantize lm_head to NF4 during inference to speed up decode and save VRAM")
    gen.add_argument("--bf16", action="store_true")
    gen.add_argument("--flash", action="store_true")
    gen.add_argument("--fit", action="store_true", help="Automatically choose NF4 offload flags for available VRAM and RAM")
    gen.add_argument("--vram-gb", type=float, help="Override detected free VRAM budget in decimal GB for --fit")
    gen.add_argument("--ram-gb", type=float, help="Override detected free RAM budget in decimal GB for --fit")
    gen.add_argument("--host-embeddings", action="store_true")
    gen.add_argument("--stream-embeddings", action="store_true")
    gen.add_argument("--host-layers", type=int, default=0)
    gen.add_argument("--host-checkpoints", action="store_true")
    gen.add_argument("--async-checkpoints", action="store_true")
    gen.add_argument("--backend", default="auto")
    gen.add_argument("--no-stop-on-eos", dest="stop_on_eos", action="store_false")
    gen.add_argument("--chat", action="store_true", help="Wrap prompt using the model chat template")
    gen.add_argument("--system", help="Optional system prompt (implies --chat)")
    gen.add_argument("--chat-template", default="auto",
                     help="Chat template (auto, chatml, llama3, llama2, plain)")
    gen.add_argument("--json", dest="as_json", action="store_true", help="Print full JSON result instead of text")
    estimate = commands.add_parser("plan", help="Estimate NF4 memory for a local model config or HuggingFace repo ID")
    estimate.add_argument("base")
    estimate.add_argument("--revision", help="HuggingFace revision or commit SHA when base is a repo ID")
    estimate.add_argument("--cache-dir", type=Path, help="Override the model cache directory")
    estimate.add_argument("--batch", type=int, default=1)
    estimate.add_argument("--length", type=int, default=2048)
    estimate.add_argument("--rank", type=int, default=4)
    estimate.add_argument("--targets", help="Comma-separated LoRA targets or preset (qv, attn, mlp, all)")
    estimate.add_argument("--fit", action="store_true", help="Automatically select offload flags for available VRAM and RAM")
    estimate.add_argument("--vram-gb", type=float, help="Override detected free VRAM budget in decimal GB for --fit")
    estimate.add_argument("--ram-gb", type=float, help="Override detected free RAM budget in decimal GB for --fit")
    estimate.add_argument("--host-layers", type=int, default=0, help="Prefetch NF4 codes from RAM for the first N blocks")
    estimate.add_argument("--async-checkpoints", action="store_true", help="Overlap host checkpoint copies with compute")
    estimate.add_argument("--host-embeddings", action="store_true")
    estimate.add_argument("--stream-embeddings", action="store_true", help="Read BF16 input rows from the shard")
    estimate.add_argument("--host-checkpoints", action="store_true", help="Estimate bf16-host checkpoint storage")
    estimate.add_argument("--checkpoint-layers", type=int, default=None,
                          help="Checkpoint only the first N layers and keep activations for the rest")
    estimate.add_argument("--accumulate-steps", type=int, default=1)
    estimate.add_argument("--dpo", action="store_true", help="Include DPO gradient buffer in memory estimate")
    estimate.add_argument("--reserve-mib", type=int, default=512)
    options = vars(command.parse_args(args))
    try:
        action = options.pop("action")
        if action == "doctor":
            report = doctor()
        elif action == "coordinator":
            serve_coordinator(
                bind=options["bind"],
                expected_workers=options["workers"],
                fragments=options["fragments"],
                outer_lr=options["outer_lr"],
                outer_momentum=options["outer_momentum"],
                quorum=options["quorum"],
                staleness_decay=options["staleness_decay"],
                token=options["token"],
            )
            return 0
        elif action == "download":
            result = download_model(**options)
            report = dict(ok=True, **result)
        elif action == "generate":
            as_json = options.pop("as_json")
            report = generate_text(**options, stream=not as_json)
            if not as_json:
                return 0
        else:
            revision = options.pop("revision")
            cache_dir = options.pop("cache_dir")
            use_fit = options.pop("fit")
            vram_gb = options.pop("vram_gb")
            ram_gb = options.pop("ram_gb")
            config = fetch_config(options.pop("base"), revision=revision, cache_dir=cache_dir)
            if use_fit:
                vram_bytes = int(vram_gb * 1e9) if vram_gb is not None else None
                ram_bytes = int(ram_gb * 1e9) if ram_gb is not None else None
                report = auto_fit(
                    config, options["batch"], options["length"], options["rank"],
                    targets=options["targets"], accumulate_steps=options["accumulate_steps"],
                    dpo=options["dpo"], reserve_mib=options["reserve_mib"],
                    vram_bytes=vram_bytes, ram_bytes=ram_bytes,
                )
            else:
                report = plan(config, **options)
        print(json.dumps(report, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, FloatingPointError) as error:
        print(json.dumps(dict(ok=False, error=str(error))), file=sys.stderr)
        return 1
    return 0
