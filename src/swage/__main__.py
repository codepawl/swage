"""Check an installed Swage environment without downloading a model."""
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
    parser.add_argument("command", choices=["doctor"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    info = doctor()
    if args.json:
        print(json.dumps(info))
    else:
        print(f"Swage {__version__} | Python {info['python']} | PyTorch {info['torch']}")
        print("CPU training step", "passed" if info["cpu_update"] else "failed")
        print("CUDA available", info["cuda_available"], "| MPS available", info["mps_available"])
    return 0 if info["cpu_update"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
