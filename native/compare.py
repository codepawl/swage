"""Cross-check the standalone CUDA engine against eager and graphed PyTorch."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from swage_native import Trainer, initial_state, layers, logits


class Reference:
    def __init__(self, dims, batch, initial, graph, head_only, cache):
        modules = []
        for w, b in layers(dims, initial[0]):
            layer = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w))
                layer.bias.copy_(torch.from_numpy(b))
            modules.extend([layer, nn.ReLU()])
        self.model = nn.Sequential(*modules[:-1]).cuda()
        if head_only:
            self.model.requires_grad_(False)
            self.model[-1].requires_grad_(True)
        self.opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                    lr=0.001, weight_decay=0.01, fused=True, capturable=graph)
        self.body = self.model[:-1] if cache else None
        self.active = self.model[-1] if cache else self.model
        self.x = torch.empty((batch, dims[-2] if cache else dims[0]), device="cuda")
        self.y = torch.empty(batch, dtype=torch.long, device="cuda")
        self.loss = torch.zeros((), device="cuda")
        self.graph = None
        self.capture = graph
        self.steps = 0

    def update(self, x, y):
        self.opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(self.active(x), y)
        loss.backward()
        self.opt.step()
        self.loss.add_(loss.detach(), alpha=len(y))

    def train_epoch(self, x=None, y=None):
        if x is not None:
            self.features = torch.from_numpy(x).cuda()
            self.labels = torch.from_numpy(y).cuda().long()
            if self.body is not None:
                with torch.no_grad():
                    self.features = torch.cat([self.body(part) for part in self.features.split(len(self.y))])
        features, labels = self.features, self.labels
        self.loss.zero_()
        batch = len(self.y)
        for a, b in zip(features.split(batch), labels.split(batch)):
            if not self.capture or self.steps < 3 or len(b) != batch:
                self.update(a, b)
            else:
                self.x.copy_(a)
                self.y.copy_(b)
                if self.graph is None:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                        self.update(self.x, self.y)
                self.graph.replay()
            self.steps += 1
        return self.loss.item() / len(labels)

    def state(self):
        params = list(self.model.parameters())
        rows = [torch.cat([p.detach().flatten() for p in params])]
        for name in ("exp_avg", "exp_avg_sq"):
            rows.append(torch.cat([(self.opt.state[p][name] if p.requires_grad
                                    else torch.zeros_like(p)).flatten() for p in params]))
        return torch.stack(rows).cpu().numpy()

    def close(self):
        self.graph = None


ENGINES = ("torch", "native", "torch_graph", "native_graph")


def data(dims, rows, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, dims[0]), dtype=np.float32)
    target = rng.standard_normal((dims[0], dims[-1]), dtype=np.float32)
    return x, (x @ target).argmax(1).astype(np.int32), target


def train(name, dims, batch, x, y, head, epochs, resident=False, cache=False):
    initial = initial_state(dims)
    start = perf_counter()
    graph = name.endswith("_graph")
    if name.startswith("torch"):
        trainer = Reference(dims, batch, initial, graph, head, cache)
    else:
        trainer = Trainer(dims, batch, state=initial, graph=graph, head_only=head, cache_body=cache)
    times, losses = [], []
    try:
        for epoch in range(epochs):
            losses.append(trainer.train_epoch() if resident and epoch else trainer.train_epoch(x, y))
            end = perf_counter()
            times.append(end - start)
            start = end
        state = trainer.state()
    finally:
        trainer.close()
    return {"seconds": times, "loss": losses}, state


def case(dims, batch, rows, head, rounds, resident, cache=False):
    x, y, target = data(dims, rows, 71)
    test, _, _ = data(dims, 256, 83)
    truth = (test @ target).argmax(1)
    # Check identical initial weights, four full batches and a partial batch.
    short = slice(0, 4 * batch + 3)
    baseline, ref = train("torch", dims, batch, x[short], y[short], head, 1, cache=cache)
    check = {}
    for name in ENGINES[1:]:
        stats, state = train(name, dims, batch, x[short], y[short], head, 1, cache=cache)
        errors = np.max(np.abs(state - ref), axis=1)
        check[name] = {"max_abs_weights_m_v": errors.tolist(),
                       "loss_delta": abs(stats["loss"][0] - baseline["loss"][0]),
                       "pass": bool((errors <= [1e-4, 1e-5, 1e-6]).all() and
                                    abs(stats["loss"][0] - baseline["loss"][0]) < 1e-5)}
    records = []
    for r in range(rounds):
        states, row = {}, {}
        for name in ENGINES[r % 4:] + ENGINES[:r % 4]:
            row[name], states[name] = train(name, dims, batch, x, y, head, 3, resident, cache)
        pred = logits(dims, states["torch"][0], test).argmax(1)
        for name, state in states.items():
            row[name]["final_max_abs_weights_m_v"] = np.max(np.abs(state - states["torch"]), axis=1).tolist()
            predictions = logits(dims, state[0], test).argmax(1)
            row[name]["prediction_agreement"] = float((predictions == pred).mean())
            row[name]["heldout_accuracy"] = float((predictions == truth).mean())
        records.append(row)
    warm = {name: median(t for r in records for t in r[name]["seconds"][1:]) for name in ENGINES}
    cold = {name: median(r[name]["seconds"][0] for r in records) for name in ENGINES}
    return {"dims": dims, "batch": batch, "rows": rows, "head_only": head,
            "five_step_check": check, "first_epoch_s": cold, "warm_epoch_s": warm, "resident": resident, "cache_body": cache, "trials": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-study", action="store_true")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.rounds < 1:
        parser.error("Choose a new output path and positive rounds")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "torch_cuda": torch.version.cuda, "python": platform.python_version(),
              "numpy": np.__version__, "rounds": args.rounds, "cases": []}
    with torch.cuda.stream(torch.cuda.Stream()):
        # Initialize both libraries before measuring. Each run creates a fresh model.
        x, y, _ = data([32, 64, 8], 512, 17)
        for name in ENGINES:
            train(name, [32, 64, 8], 64, x, y, False, 1)
        for dims, batch, rows, head in [([32, 64, 8], 128, 16384, False),
                                         ([128, 256, 128, 32], 128, 16384, False),
                                         ([256, 512, 256, 64], 256, 16384, True)]:
            if args.cache_study and not head:
                continue
            modes = [(True, False), (True, True)] if args.cache_study else [(False, False), (True, False)]
            for resident, cache in modes:
                item = case(dims, batch, rows, head, args.rounds, resident, cache)
                report["cases"].append(item)
                print(dims, resident, cache, item["five_step_check"]["native_graph"], item["warm_epoch_s"], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not all(v["pass"] for c in report["cases"] for v in c["five_step_check"].values()):
        raise SystemExit("Five-step comparison failed. Inspect the recorded errors.")


if __name__ == "__main__":
    main()
