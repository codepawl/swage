"""Train, fine-tune and inspect single-device Swage runs."""
import argparse
import json
import platform
import sys

import torch

from . import Loop, __version__


def doctor():
    weight = torch.nn.Parameter(torch.tensor(1.0, device="cpu"))
    loop = Loop(lambda x: (weight - x).square(), torch.optim.SGD([weight], lr=0.25))
    loss = loop.step(torch.tensor(0.0, device="cpu"))
    return {
        "swage": __version__,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cpu_update": loss.item() == 1.0 and weight.item() == 0.5,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="swage", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("doctor", help="Check PyTorch and run one CPU update")
    start = commands.add_parser("demo", help="Create example CSVs and recipes, then train a classifier")
    start.add_argument("folder")
    start.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    train = commands.add_parser("train", help="Run a classification or causal_lm JSON recipe")
    train.add_argument("recipe")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--until-epoch", type=int)
    infer = commands.add_parser("predict", help="Classify a row with an exported tabular model")
    infer.add_argument("model")
    infer.add_argument("values", type=float, nargs="+")
    for command in (check, start, train, infer):
        command.add_argument("--json", action="store_true", help="Emit one JSON document on stdout")
    args = parser.parse_args()
    from .recipes import demo, predict, train_recipe
    try:
        if args.command == "doctor":
            result = doctor()
        elif args.command == "predict":
            result = predict(args.model, args.values)
        else:
            def progress(row):
                print(f"Epoch {row['epoch']}  step {row['step']}  loss {row['train_loss']:.6f}  "
                      f"validation {row['validation']['loss']:.6f}", file=sys.stderr, flush=True)

            if args.command == "demo":
                result = train_recipe(demo(args.folder, args.device), callbacks=[progress])
            else:
                result = train_recipe(args.recipe, resume=args.resume, until_epoch=args.until_epoch,
                                      callbacks=[progress])
    except (OSError, KeyError, RuntimeError, ValueError, TypeError, FloatingPointError) as exc:
        error = {"error": type(exc).__name__, "message": str(exc)}
        print(json.dumps(error) if args.json else str(exc), file=sys.stdout if args.json else sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, allow_nan=False))
    elif args.command == "doctor":
        print(f"Swage {__version__} | Python {result['python']} | PyTorch {result['torch']}")
        print("CPU training step", "passed" if result["cpu_update"] else "failed")
        print("CUDA available", result["cuda_available"], "| MPS available", result["mps_available"])
    elif "artifact" in result:
        print(f"{result['phase']} on {result['device']} | best epoch {result['best_epoch']} | "
              f"validation loss {result['best_loss']:.6f}")
        print(f"Output {result['output']} | best export {result['artifact']}")
    else:
        print(json.dumps(result, indent=2))
    return 0 if result.get("cpu_update", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
