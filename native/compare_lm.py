"""Pretrained decoder benchmark. Only this comparison needs PyTorch."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import accelerate
import lightning_fabric
import numpy as np
import peft
import torch
import transformers
from torch.nn import functional as F
from transformers import LlamaForCausalLM

from decoder import Decoder, initial, read_config, shape, specs


def reference(base, config, rank):
    model = LlamaForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.float32,
                                            attn_implementation="sdpa").cuda()
    model.config.use_cache = False
    if rank:
        cfg = peft.LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=rank,
                              target_modules=["q_proj", "v_proj"], lora_dropout=0.)
        model = peft.get_peft_model(model, cfg)
        rng = np.random.default_rng(42)
        params = dict(model.named_parameters())
        for key, size in specs(shape(config, 1, 1, rank)):
            if ".lora_" in key:
                name = "base_model.model." + key.replace(".weight", ".default.weight")
                params[name].data.copy_(torch.from_numpy(initial(key, size, rng, 0.02)))
    model.train()
    return model


def torch_trial(name, base, config, rank, batches, accel, fabric, lr):
    model = reference(base, config, rank)
    graph_mode = name == "torch_graph"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.01, fused=True, capturable=graph_mode)
    backward = torch.Tensor.backward
    if name == "accelerate":
        model, opt = accel.prepare(model, opt)
        backward = accel.backward
    elif name == "fabric":
        model, opt = fabric.setup(model, opt)
        backward = fabric.backward
    x, y = [torch.empty_like(torch.from_numpy(a), device="cuda", dtype=torch.long) for a in batches[0]]

    def update():
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids=x, use_cache=False).logits
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        backward(loss)
        opt.step()
        return loss

    torch.cuda.synchronize()
    losses, times, graph = [], [], None
    for i, (a, b) in enumerate(batches):
        start = perf_counter()
        x.copy_(torch.from_numpy(a))
        y.copy_(torch.from_numpy(b))
        if graph_mode and i >= 3:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = update()
            graph.replay()
        else:
            result = update()
        losses.append(result.item())
        times.append(perf_counter() - start)
    return dict(losses=losses, seconds=times)


def native_trial(name, base, config, rank, batches, lr):
    losses, times = [], []
    with Decoder(config, *batches[0][0].shape, rank=rank, base=base, lr=lr,
                 graph=name == "native_graph") as engine:
        for x, y in batches:
            start = perf_counter()
            losses.append(engine.run(x, y))
            times.append(perf_counter() - start)
    return dict(losses=losses, seconds=times)


def benchmark(args):
    config = read_config(args.base)
    accel = accelerate.Accelerator()
    fabric = lightning_fabric.Fabric(accelerator="cuda", devices=1)
    fabric.launch()
    names = ["torch", "accelerate", "fabric", "torch_graph", "native", "native_graph"]
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  torch_cuda=torch.version.cuda, transformers=transformers.__version__, peft=peft.__version__,
                  accelerate=accelerate.__version__, fabric=lightning_fabric.__version__,
                  model=args.base.name, base_revision=args.base_revision, length=args.length,
                  steps=args.steps, rounds=args.rounds, cases=[])
    rng = np.random.default_rng(19)
    batches = []
    for i in range(args.steps):
        t = rng.integers(0, config["vocab_size"], size=(1, args.length + 1), dtype=np.int64)
        y = t[:, 1:].copy()
        y[:, :i % 4] = -100
        batches.append((t[:, :-1].copy(), y))
    for rank in args.ranks:
        # Short runs with the same supervised positions, no schedule or clipping.
        lr = 1e-4 if rank else 1e-6
        trials = []
        for r in range(args.rounds):
            trial = {}
            order = names[r % len(names):] + names[:r % len(names)]
            if args.rounds == 2 and r == 1:
                order = names[::-1]
            for name in order:
                gc.collect()
                torch.cuda.empty_cache()
                if name.startswith("native"):
                    row = native_trial(name, args.base, config, rank, batches, lr)
                else:
                    row = torch_trial(name, args.base, config, rank, batches, accel, fabric, lr)
                if name == "accelerate":
                    accel.free_memory()
                trial[name] = row
                print(rank, r, name, row["losses"][0], row["losses"][-1], median(row["seconds"][4:]), flush=True)
            ref = np.asarray(trial["torch"]["losses"])
            for row in trial.values():
                row["max_abs_loss_delta"] = float(np.abs(ref - row["losses"]).max())
            trials.append(trial)
        summary = {}
        for name in names:
            warm = median(t for trial in trials for t in trial[name]["seconds"][4:])
            summary[name] = dict(warm_step_s=warm, input_tokens_per_s=args.length / warm,
                                 total_s=median(sum(t[name]["seconds"]) for t in trials),
                                 max_abs_loss_delta=max(t[name]["max_abs_loss_delta"] for t in trials))
        report["cases"].append(dict(rank=rank, lr=lr, summary=summary, trials=trials))
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    # Loss parity for this short run is a check, not proof of matched long training.
    if any(row["max_abs_loss_delta"] > 0.01 for case in report["cases"] for row in case["summary"].values()):
        raise SystemExit("Absolute loss error exceeded 0.01. Review the saved trials.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--base-revision", help="Source commit for the local checkpoint")
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--ranks", type=int, nargs="+", default=[0, 4])
    args = p.parse_args()
    if args.output.exists() or args.steps < 5 or args.rounds < 1 or args.length < 4:
        p.error("Choose a new path, at least five steps, four tokens and one round")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
