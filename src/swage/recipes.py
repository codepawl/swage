"""Portable JSON recipes. Relative paths resolve beside the recipe."""
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from .checkpoint import atomic_save
from .trainer import Config, Trainer, seed_all, _write_json


class TabularModel(nn.Module):
    def __init__(self, inputs, hidden, classes):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        return self.head(self.body(x))


def csv_data(path, target, classes, features=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        names = [name for name in fields if name != target]
        if not names or target not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{path.name} needs unique feature columns and {target}")
        if features is not None and names != features:
            raise ValueError("Feature names or order differ")
        xs, ys = [], []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row {reader.line_num}")
            xs.append([float(row[key]) for key in names])
            ys.append(int(row[target]))
    if not xs or not 0 <= min(ys) <= max(ys) < classes:
        raise ValueError("Provide nonempty rows with zero-based integer class labels")
    x = torch.tensor(xs, dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("Features must be finite")
    return TensorDataset(x, torch.tensor(ys)), names


def accuracy(model, batch):
    x, y = batch
    return {"accuracy": (model(x).argmax(1) == y).float().mean()}


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1048576), b""):
            h.update(part)
    return h.hexdigest()


def train_recipe(path, *, resume=False, until_epoch=None, callbacks=()):
    path = Path(path).resolve()
    root = path.parent
    recipe = json.loads(path.read_text(encoding="utf8"))
    unknown = recipe.keys() - {"task", "train", "valid", "output", "training", "model"}
    if unknown:
        raise ValueError(f"Unknown recipe fields {sorted(unknown)}")
    train, valid, folder = (root / recipe[k] for k in ("train", "valid", "output"))
    if train.resolve() == valid.resolve():
        raise ValueError("Provide separate training and validation files")
    config = Config(**recipe["training"])
    seed_all(config.seed)
    options = recipe["model"].copy()
    identity = dict(recipe=recipe, train=_hash(train), valid=_hash(valid))
    if recipe["task"] == "classification":
        target = options.pop("target", "label")
        classes = options.pop("classes")
        hidden = options.pop("hidden", 64)
        base = options.pop("init_from", None)
        head_only = options.pop("head_only", False)
        if options or classes < 2 or hidden < 1 or (head_only and not base):
            raise ValueError("Check model fields, dimensions and init_from for head_only")
        training, features = csv_data(train, target, classes)
        validation, _ = csv_data(valid, target, classes, features)
        model = TabularModel(len(features), hidden, classes)
        if base:
            identity["base"] = _hash(root / base)
            payload = torch.load(root / base, map_location="cpu", weights_only=True)
            if payload["features"] != features:
                raise ValueError("Base feature names or order differ")
            if head_only:
                body = {k[5:]: v for k, v in payload["weights"].items() if k.startswith("body.")}
                model.body.load_state_dict(body)
                model.body.requires_grad_(False)
            else:
                model.load_state_dict(payload["weights"])
        trainer = Trainer(model, config, metrics=accuracy, callbacks=callbacks)
        def export():
            atomic_save(dict(features=features, hidden=hidden, classes=classes,
                             weights=model.state_dict()), folder / "model.pt")
            return "model.pt"
    elif recipe["task"] == "causal_lm":
        from .language import language_task
        trainer, training, validation, export = language_task(
            root, train, valid, folder, options, config, callbacks, identity)
    else:
        raise ValueError("Choose classification or causal_lm")
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    result = trainer.fit(training, validation, folder, resume=resume,
                         until_epoch=until_epoch, run_id=run_id)
    artifact = export()
    summary = dict(result, artifact=artifact, task=recipe["task"], run_id=run_id)
    _write_json(folder / "run.json", summary)
    return dict(summary, output=str(folder))


def demo(folder, device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Choose an empty demo directory")
    generator = torch.Generator().manual_seed(315)
    for split, count in (("train", 256), ("valid", 64)):
        x = torch.randn(count, 4, generator=generator)
        y = (x[:, 0] - 0.7*x[:, 1] + x[:, 2] > 0).long()
        with (folder / f"{split}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["a", "b", "c", "d", "label"])
            writer.writerows(row + [label] for row, label in zip(x.tolist(), y.tolist()))
    recipe = dict(task="classification", train="train.csv", valid="valid.csv",
                  model=dict(classes=2, hidden=32), output="run",
                  training=asdict(Config(epochs=4, batch_size=16, accumulation=2,
                                         lr=0.015, schedule="cosine", device=device)))
    _write_json(folder / "train.json", recipe)
    recipe["model"].update(init_from="run/model.pt", head_only=True)
    recipe["output"] = "tuned"
    _write_json(folder / "tune.json", recipe)
    return folder / "train.json"


def predict(path, values):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    names = payload["features"]
    if len(values) != len(names) or not all(map(math.isfinite, values)):
        raise ValueError(f"Provide finite values in order {names}")
    model = TabularModel(len(names), payload["hidden"], payload["classes"])
    model.load_state_dict(payload["weights"])
    model.eval()
    with torch.no_grad():
        probs = model(torch.tensor([values], dtype=torch.float32))[0].softmax(0)
    return dict(label=int(probs.argmax()), probabilities=probs.tolist(), features=names)
