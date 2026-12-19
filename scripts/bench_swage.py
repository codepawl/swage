"""Matched single-GPU microbenchmarks. No downloads or pretrained checkpoints."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
import accelerate
import lightning_fabric
import transformers
import peft
from swage import Loop, Replay, __version__

ENGINES = ("torch", "swage", "accelerate", "fabric", "replay")
TASKS = ("causal", "bert_lora", "resnet18", "audio")
SEED = 315


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(2048, 128)
        self.pos = nn.Parameter(torch.randn(1, 96, 128) * .01)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(128, 4, 512, dropout=0., batch_first=True, norm_first=True)
            for _ in range(4))
        self.head = nn.Linear(128, 2048)
        self.register_buffer("mask", torch.ones(96, 96, dtype=torch.bool).triu(1))

    def forward(self, x):
        h = self.embed(x) + self.pos
        for block in self.layers:
            h = block(h, src_mask=self.mask, is_causal=True)
        return self.head(h)


class Objective(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        if task == "causal":
            self.net = Decoder()
        elif task == "bert_lora":
            cfg = transformers.BertConfig(
                vocab_size=2048, hidden_size=128, num_hidden_layers=4, num_attention_heads=4,
                intermediate_size=512, num_labels=4, hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
            model = transformers.BertForSequenceClassification(cfg)
            self.net = peft.get_peft_model(model, peft.LoraConfig(
                r=8, lora_alpha=8, target_modules=["query", "value"], modules_to_save=["classifier"]))
        elif task == "resnet18":
            self.net = torchvision.models.resnet18(weights=None, num_classes=10)
        elif task == "audio":
            layers = []
            c = 1
            for width in (32, 64, 96, 128):
                layers.extend([nn.Conv1d(c, width, 7, stride=4, padding=3), nn.BatchNorm1d(width), nn.SiLU()])
                c = width
            self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, 12))

    def forward(self, batch):
        x, y = batch
        if self.task == "bert_lora":
            scores = self.net(input_ids=x, attention_mask=torch.ones_like(x)).logits
        else:
            scores = self.net(x)
        return F.cross_entropy(scores.flatten(0, -2), y.flatten())


def sample(task):
    if task == "causal":
        text = torch.randint(2048, (8, 97))
        return text[:, :-1].contiguous(), text[:, 1:].contiguous()
    if task == "bert_lora":
        return torch.randint(1, 2048, (8, 96)), torch.randint(4, (8,))
    if task == "resnet18":
        return torch.randn(8, 3, 64, 64), torch.randint(10, (8,))
    return torch.randn(16, 1, 4096), torch.randint(12, (16,))


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def native_graph(obj, opt, stream):
    """Direct PyTorch control for the same optimization, without Swage."""
    graph = None
    slots = None
    output = None
    updates = 0

    def update():
        opt.zero_grad(set_to_none=True)
        loss = obj(slots)
        loss.backward()
        opt.step()
        return loss.detach()

    def step(batch):
        nonlocal graph, slots, output, updates
        if slots is None:
            slots = tuple(torch.empty_like(x) for x in batch)
        for dst, src in zip(slots, batch):
            dst.copy_(src)
        updates += 1
        if updates <= 3:
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                value = update()
            current.wait_stream(stream)
            value.record_stream(current)
            return value
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = update()
        graph.replay()
        return output.clone()

    return step


def released_loop():
    """Use the installed v0.1.0 wheel for the old eager path, separately from this checkout."""
    from importlib.metadata import distributions
    from importlib.util import module_from_spec, spec_from_file_location

    old = next((dist for dist in distributions(name="swage-train")
                if dist.version == "0.1.0"), None)
    if old is None:
        raise ValueError("The release comparison needs swage-train 0.1.0 installed")
    spec = spec_from_file_location("swage_v1_loop", old.locate_file("swage/loop.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Loop


def trial(template, batches, engine, accelerator, fabric, stream, accumulation, baseline=None):
    resident = torch.cuda.memory_allocated()
    torch.manual_seed(SEED)
    model = copy.deepcopy(template).cuda().train()
    params = [p for p in model.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats()
    start = now()
    opt = torch.optim.AdamW(params, lr=0.0003, fused=True, capturable=True)
    obj = model
    if engine == "fabric":
        obj, opt = fabric.setup(model, opt)
    elif engine == "accelerate":
        obj, opt = accelerator.prepare(model, opt)
    if engine == "torch_graph":
        step = native_graph(obj, opt, stream)
    elif engine == "v0.1.0":
        step = baseline(obj, opt).accumulate
    elif engine in ("swage", "replay"):
        loop = Replay(obj, opt, stream=stream) if engine == "replay" else Loop(obj, opt)
        step = loop.accumulate if accumulation > 1 else loop.step
    else:
        backward = {"torch": torch.Tensor.backward, "accelerate": accelerator.backward,
                    "fabric": fabric.backward}[engine]

        def step(batch):
            opt.zero_grad(set_to_none=True)
            if accumulation == 1:
                loss = obj(batch)
                backward(loss)
                value = loss.detach()
            else:
                value = 0
                for microbatch in batch:
                    part = obj(microbatch) * (1 / accumulation)
                    backward(part)
                    value = value + part.detach()
            opt.step()
            return value

    ready = now()
    losses = [step(batch) for batch in batches[:5]]
    warm = now()
    losses.extend(step(batch) for batch in batches[5:])
    end = now()
    peak = torch.cuda.max_memory_allocated()
    trace = torch.stack(losses).tolist()
    if not all(map(math.isfinite, trace)):
        raise RuntimeError("Nonfinite loss")
    raw_opt = getattr(opt, "optimizer", opt)
    states = [raw_opt.state[p] for p in params]
    if any(s["step"].item() != len(batches) for s in states):
        raise RuntimeError("Unexpected AdamW step count")
    examples = len(batches[0][0]) if accumulation == 1 else sum(len(b[0]) for b in batches[0])
    result = dict(setup_s=ready-start, first_five_s=warm-ready, steady_s=end-warm, total_s=end-start,
                  examples_s=len(batches)*examples/(end-start),
                  steady_examples_s=(len(batches)-5)*examples/(end-warm),
                  resident_bytes=resident, incremental_bytes=peak-resident, peak_bytes=peak, losses=trace, final=digest(model.state_dict().values()),
                  adam=digest(s[k] for s in states for k in ("step", "exp_avg", "exp_avg_sq")))
    if engine == "accelerate":
        accelerator.free_memory()
    return result


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--strict", action="store_true", help="Require deterministic kernels and reuse one side stream")
    parser.add_argument("--graph-pair", action="store_true", help="Compare Swage to direct CUDA Graphs")
    parser.add_argument("--accumulation", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Microbatches per optimizer update")
    parser.add_argument("--release-pair", action="store_true", help="Compare with the installed 0.1.0 wheel")
    a = parser.parse_args()
    if a.graph_pair and a.accumulation != 1:
        parser.error("Native graph control covers single batches only")
    engines = ("torch_graph", "replay") if a.graph_pair else ENGINES
    baseline = None
    if a.release_pair:
        if not a.strict or a.accumulation == 1 or a.graph_pair:
            parser.error("Use --release-pair with --strict and --accumulation greater than 1")
        baseline = released_loop()
        engines = ("v0.1.0", "replay")
    if a.graph_pair and not a.strict:
        parser.error("Use --strict for the direct graph control")
    if a.strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    if not re.fullmatch("[a-z0-9_-]{1,48}", a.name) or not 6 <= a.steps <= 1000 or not 1 <= a.rounds <= 20:
        parser.error("Need a lowercase name, 6 to 1000 steps and 1 to 20 rounds")
    path = ROOT / "results" / f"swage-{a.name}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        parser.error("Use a fresh name")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    accelerator = accelerate.Accelerator(mixed_precision="no")
    fabric = lightning_fabric.Fabric(accelerator="cuda", devices=1)
    fabric.launch()
    stream = torch.cuda.Stream() if a.strict else None
    report = dict(schema=1, accumulation=a.accumulation, strict=a.strict, seed=SEED, steps=a.steps, rounds=a.rounds, device=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda, torch=str(torch.__version__), swage=__version__,
                  accelerate=accelerate.__version__, fabric=lightning_fabric.__version__,
                  transformers=transformers.__version__, peft=peft.__version__, torchvision=torchvision.__version__,
                  synthetic=True, precision="fp32", phase="running", tasks={})
    save(path, report)
    rng = random.Random(SEED)
    failed = False
    for task in TASKS:
        torch.manual_seed(SEED)
        model = Objective(task)
        samples = [sample(task) for _ in range(8)]
        batches = [tuple(t.cuda() for t in pair) for pair in samples]
        ordered = [batches[i % len(batches)] for i in range(a.steps * a.accumulation)]
        if a.accumulation > 1:
            ordered = [ordered[i:i+a.accumulation] for i in range(0, len(ordered), a.accumulation)]
        data = dict(shape=list(samples[0][0].shape), parameters=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    initial=digest(model.state_dict().values()), inputs=digest(t for b in samples for t in b),
                    trials=[], summary={})
        report["tasks"][task] = data
        save(path, report)
        # Equal untimed device warmup and one validation of the eager baseline.
        reference = trial(model, ordered, "torch", accelerator, fabric, stream, a.accumulation)
        if reference["final"] == data["initial"]:
            raise RuntimeError("Weights unchanged")
        data["reference"] = reference
        order = list(engines)
        rng.shuffle(order)
        for i in range(a.rounds):
            for engine in order:
                gc.collect()
                row = dict(engine=engine, round=i+1)
                try:
                    row.update(trial(model, ordered, engine, accelerator, fabric, stream, a.accumulation, baseline))
                    row["exact"] = all(row[k] == reference[k] for k in ("final", "adam", "losses"))
                    failed |= not row["exact"]
                except Exception as exc:
                    row.update(error=type(exc).__name__ + ": " + str(exc)[:550], exact=False)
                    failed = True
                data["trials"].append(row)
                save(path, report)
                print(task, i+1, engine, row.get("total_s"), row["exact"], row.get("error",""), flush=True)
            order = order[1:] + order[:1]
        for engine in engines:
            runs = [r for r in data["trials"] if r["engine"] == engine]
            if all(r["exact"] for r in runs):
                data["summary"][engine] = {k: median(r[k] for r in runs)
                    for k in ("total_s", "steady_s", "incremental_bytes", "peak_bytes", "examples_s", "steady_examples_s")}
        save(path, report)
    report["phase"] = "failed" if failed else "complete"
    save(path, report)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
