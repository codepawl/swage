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
from transformers import AutoModelForCausalLM

from decoder import Decoder, initial, read_config, shape, specs


def reference(base, config, rank, bf16=False):
    dtype = torch.bfloat16 if bf16 and rank else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=dtype,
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


def torch_trial(name, base, config, rank, batches, accel, fabric, lr, bf16, snapshot=None, observer=None, feedback=None):
    torch.cuda.reset_peak_memory_stats()
    loading = perf_counter()
    model = reference(base, config, rank, bf16)
    if observer:
        torch.cuda.synchronize()
        observer["load_s"] = perf_counter() - loading
    graph_mode = name.endswith("_graph")
    chunked = name in ("torch_chunk_graph", "torch_checkpoint_graph")
    if name == "torch_checkpoint_graph":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
            "use_reentrant": False, "preserve_rng_state": False,
        })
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
        if chunked:
            # Match the native frozen-head memory bound without retaining an
            # autograd graph for every logits slice. No dropout in this benchmark.
            base_model = model.get_base_model()
            h = base_model.model(input_ids=x, use_cache=False).last_hidden_state
            dx = torch.empty_like(h)
            total = y.ne(-100).sum()
            loss = torch.zeros((), dtype=torch.float32, device=x.device)
            for start in range(0, x.size(1), 256):
                ix = slice(start, start+256)
                part = h[:, ix].detach().requires_grad_(True)
                scores = base_model.lm_head(part).float().flatten(0, 1)
                value = F.cross_entropy(scores, y[:, ix].reshape(-1), reduction="sum") / total
                dx[:, ix].copy_(torch.autograd.grad(value, part)[0])
                loss.add_(value.detach())
                del scores, value
            h.backward(dx)
            opt.step()
            return loss
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and not rank, cache_enabled=False):
            logits = model(input_ids=x, use_cache=False).logits
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
        backward(loss)
        opt.step()
        return loss

    torch.cuda.synchronize()
    losses, times, graph = [], [], None
    if feedback:
        feedback.evaluate(model, 0, torch)
    if observer:
        observer["ready_s"] = perf_counter() - observer["start"]
    for i, (a, b) in enumerate(batches):
        start = perf_counter()
        x.copy_(torch.from_numpy(a))
        y.copy_(torch.from_numpy(b))
        if graph_mode and i >= 3:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                capture = perf_counter()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = update()
                if observer:
                    observer["capture_s"] = perf_counter() - capture
            graph.replay()
        else:
            result = update()
        losses.append(result.item())
        times.append(perf_counter() - start)
        if observer and i == 0:
            observer["first_update_s"] = perf_counter() - observer["start"]
        if feedback:
            feedback.evaluate(model, i+1, torch)
    if snapshot is not None:
        snapshot()
    return dict(losses=losses, seconds=times, free_bytes=torch.cuda.mem_get_info()[0],
                torch_peak_allocated=torch.cuda.max_memory_allocated(),
                trainable_dtypes=sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}))


def native_trial(name, base, config, rank, batches, lr, bf16):
    losses, times = [], []
    tuning_s, plans = 0., 0
    with Decoder(config, *batches[0][0].shape, rank=rank, base=base, lr=lr,
                 graph=name != "native", bf16=bf16, flash="flash" in name,
                 checkpoint_blocks="checkpoint" in name, backend="native") as engine:
        if name.endswith("tuned"):
            started = perf_counter()
            plans = engine.tune()
            tuning_s = perf_counter() - started
        for x, y in batches:
            start = perf_counter()
            losses.append(engine.run(x, y))
            times.append(perf_counter() - start)
        free = torch.cuda.mem_get_info()[0]
    return dict(losses=losses, seconds=times, free_bytes=free, tuning_s=tuning_s, plans=plans)


def benchmark(args):
    config = read_config(args.base)
    accel = accelerate.Accelerator()
    fabric = lightning_fabric.Fabric(accelerator="cuda", devices=1)
    fabric.launch()
    names = args.engines
    transformers.utils.logging.disable_progress_bar()
    if args.bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16")
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  torch_cuda=torch.version.cuda, transformers=transformers.__version__, peft=peft.__version__,
                  accelerate=accelerate.__version__, fabric=lightning_fabric.__version__,
                  model=args.base.name, base_revision=args.base_revision, length=args.length,
                  bf16=args.bf16, reference=names[0], loss_tolerance=args.loss_tolerance,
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
                torch.cuda.synchronize()
                free = torch.cuda.mem_get_info()[0]
                if name.startswith("native"):
                    row = native_trial(name, args.base, config, rank, batches, lr, args.bf16)
                else:
                    row = torch_trial(name, args.base, config, rank, batches, accel, fabric, lr, args.bf16)
                if name == "accelerate":
                    accel.free_memory()
                row["resident_delta_bytes"] = free - row.pop("free_bytes")
                trial[name] = row
                print(rank, r, name, row["losses"][0], row["losses"][-1], median(row["seconds"][4:]), flush=True)
            ref = np.asarray(trial[names[0]]["losses"])
            for row in trial.values():
                row["max_abs_loss_delta"] = float(np.abs(ref - row["losses"]).max())
            trials.append(trial)
        summary = {}
        for name in names:
            warm = median(t for trial in trials for t in trial[name]["seconds"][4:])
            elapsed = [sum(t[name]["seconds"]) + t[name].get("tuning_s", 0) for t in trials]
            summary[name] = dict(warm_step_s=warm, input_tokens_per_s=args.length / warm,
                                 total_with_tuning_s=median(elapsed),
                                 resident_delta_bytes=median(t[name]["resident_delta_bytes"] for t in trials),
                                 tuning_s=median(t[name].get("tuning_s", 0) for t in trials),
                                 total_s=median(sum(t[name]["seconds"]) for t in trials),
                                 max_abs_loss_delta=max(t[name]["max_abs_loss_delta"] for t in trials))
        report["cases"].append(dict(rank=rank, lr=lr, summary=summary, trials=trials))
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")
    # Loss parity for this short run is a check, not proof of matched long training.
    if any(row["max_abs_loss_delta"] > args.loss_tolerance for case in report["cases"] for row in case["summary"].values()):
        raise SystemExit("Absolute loss error exceeded the configured tolerance. Review the saved trials.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--base-revision", help="Source commit for the local checkpoint")
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--ranks", type=int, nargs="+", default=[0, 4])
    defaults = ["torch", "accelerate", "fabric", "torch_graph", "native", "native_graph"]
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--engines", nargs="+", default=defaults, choices=defaults+["native_flash","native_tuned","native_flash_tuned",
                     "native_checkpoint_tuned","native_flash_checkpoint_tuned",
                     "torch_chunk_graph","torch_checkpoint_graph"],
                   help="The first entry provides the loss reference")
    p.add_argument("--loss-tolerance", type=float, default=0.01)
    args = p.parse_args()
    if len(set(args.engines)) != len(args.engines) or not 0 < args.loss_tolerance < float("inf"):
        p.error("Choose distinct engines and a positive finite loss tolerance")
    if any(k.endswith("tuned") for k in args.engines) and (not args.bf16 or min(args.ranks) <= 0):
        p.error("Tuned engines require --bf16 and positive --ranks")
    if set(args.engines) & {"torch_chunk_graph", "torch_checkpoint_graph"} and (
            not args.bf16 or min(args.ranks) <= 0):
        p.error("Chunked PyTorch engines require BF16 LoRA")
    if args.output.exists() or args.steps < 5 or args.rounds < 1 or args.length < 4:
        p.error("Choose a new path, at least five steps, four tokens and one round")
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args)
