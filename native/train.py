"""Train or fine-tune a dense classifier without PyTorch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from swage_native import Trainer, initial_state, logits


def dataset(path, classes, names=None):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if "label" not in header or len(header) < 2 or len(set(header)) != len(header):
            raise ValueError("Use unique column names and one label column")
        target = header.index("label")
        header.pop(target)
        if names is not None and names != header:
            raise ValueError("Feature names or order differ")
        rows, labels = [], []
        for row in reader:
            if len(row) != len(header) + 1:
                raise ValueError(f"Check CSV row {reader.line_num}")
            labels.append(int(row.pop(target)))
            rows.append(row)
    x = np.asarray(rows, dtype=np.float32)
    if not labels or min(labels) < 0 or max(labels) >= classes or not np.isfinite(x).all():
        raise ValueError("Expected finite inputs and labels in range")
    return x, np.asarray(labels, dtype=np.int32), header


def evaluate(dims, weights, x, y):
    scores = logits(dims, weights, x).astype(np.float64)
    scores -= scores.max(1, keepdims=True)
    loss = np.log(np.exp(scores).sum(1)) - scores[np.arange(len(x)), y]
    if not np.isfinite(loss).all():
        raise FloatingPointError("Nonfinite validation loss")
    return float(loss.mean()), float((scores.argmax(1) == y).mean())


def fit(args):
    train, labels, features = dataset(args.train, args.classes)
    valid, targets, _ = dataset(args.valid, args.classes, features)
    dims = [len(features), *args.hidden, args.classes]
    fingerprint = hashlib.sha256()
    for arr in (train, labels, valid, targets):
        fingerprint.update(str(arr.shape).encode())
        fingerprint.update(arr.tobytes())
    config = dict(dims=dims, features=features, seed=args.seed, batch=args.batch, lr=args.lr,
                  wd=args.wd, head_only=args.head_only, fixed_order=args.fixed_order,
                  data=fingerprint.hexdigest())
    output = args.output
    if args.epochs < 1 or args.seed < 0:
        raise ValueError("Use positive epochs and a nonnegative seed")
    path = output / "checkpoint.npz"
    state = initial_state(dims, args.seed)
    history, step, best_loss = [], 0, float("inf")
    if args.resume:
        with np.load(path, allow_pickle=False) as ck:
            if config != json.loads(str(ck["config"])):
                raise ValueError("Dataset or settings changed")
            step, state, best = int(ck["step"]), ck["state"], ck["best"]
            history = json.loads(str(ck["history"]))
            best_loss = min(r["valid_loss"] for r in history)
            if args.epochs <= len(history):
                raise ValueError("Specify a higher total epoch count")
    elif args.init_from:
        with np.load(args.init_from, allow_pickle=False) as ck:
            if ck["features"].tolist() != features or ck["dims"].tolist() != dims:
                raise ValueError("Feature names or architecture changed")
            if ck["weights"].shape != state[0].shape:
                raise ValueError("Invalid exported weights")
            state[0] = ck["weights"]
    elif args.head_only:
        raise ValueError("--head-only requires --init-from or --resume")

    with Trainer(dims, args.batch, args.lr, args.wd, state=state, step=step,
                 head_only=args.head_only,
                 cache_body=bool(args.fixed_order and args.head_only and args.hidden)) as trainer:
        if args.fixed_order:
            trainer.upload(train, labels)
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
        for epoch in range(len(history) + 1, args.epochs + 1):
            if args.fixed_order:
                loss = trainer.train_epoch()
            else:
                order = np.random.default_rng([args.seed, epoch]).permutation(len(train))
                loss = trainer.train_epoch(train[order], labels[order])
            state = trainer.state()
            val_loss, accuracy = evaluate(dims, state[0], valid, targets)
            if val_loss < best_loss:
                best, best_loss = state[0].copy(), val_loss
            row = dict(epoch=epoch, step=trainer.step, train_loss=loss, valid_loss=val_loss,
                       accuracy=accuracy, best_loss=best_loss)
            history.append(row)
            temp = output / "checkpoint.tmp.npz"
            np.savez(temp, config=json.dumps(config), history=json.dumps(history),
                     step=trainer.step, state=state, best=best)
            temp.replace(path)
            np.savez(output / "model.tmp.npz", dims=dims, features=features, weights=best)
            (output / "model.tmp.npz").replace(output / "model.npz")
            print(json.dumps(row, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("valid", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--classes", type=int, required=True)
    p.add_argument("--hidden", type=int, nargs="*", default=[64])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--head-only", action="store_true")
    p.add_argument("--fixed-order", action="store_true",
                   help="Keep rows on GPU without reshuffling. Cache frozen features in head-only mode.")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--resume", action="store_true")
    source.add_argument("--init-from", type=Path)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
