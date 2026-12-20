"""Matched NF4 Q/V fine-tuning on UIT-VSFC. Windows, single GPU, isolated workers."""
import argparse
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
import traceback

import numpy as np
from compare_sdpa import Monitor, run
from decoder import BACKENDS, Decoder, initial, read_config, shape, specs
from weight_source import WeightSource
from quality import Feedback, PackedText, LABELS, REVISION


class Selection:
    """Keep the best trained adapter on CPU. Test scores never influence selection."""

    def __init__(self, metric, model, torch):
        self.metric, self.model, self.torch = metric, model, torch
        self.best = None
        if torch:
            self.params = [param for param in model.parameters() if param.requires_grad]

    def consider(self, scores):
        value = scores[self.metric] * (-1 if self.metric == "macro_f1" else 1)
        if self.best is not None and value >= self.best:
            return
        self.best, self.step = value, scores["step"]
        if self.torch:
            self.weights = [param.detach().cpu().clone() for param in self.params]
        else:
            self.weights = [self.model.read(name) for name in self.model.names]

    def finish(self, data, last):
        final = data.score(self.model, last, data.test, self.torch)
        selected = final
        if self.step != last:
            if self.torch:
                with self.torch.no_grad():
                    for param, weight in zip(self.params, self.weights, strict=True):
                        param.copy_(weight)
            else:
                for name, weight in zip(self.model.names, self.weights, strict=True):
                    self.model.write(name, weight)
            selected = data.score(self.model, self.step, data.test, self.torch)
        return dict(final=final, selected=selected)


class Capacity:
    """Random next-token batches for memory and speed only. No quality claims."""

    def __init__(self, args, config):
        self.digest = sha256()
        self.steps = {args.steps}
        self.train, self.history = [], []
        rng = np.random.default_rng(args.seed)
        for i in range(args.steps):
            ids = rng.integers(0, config["vocab_size"], (1, args.length+1), dtype=np.int64)
            x, y = ids[:, :-1].copy(), ids[:, 1:].copy()
            y[:, :i % 4] = -100
            self.train.append((x, y))
            self.digest.update(x.tobytes())
            self.digest.update(y.tobytes())

    def evaluate(self, *args):
        pass


def reference(args, engine, config, row, *, with_optimizer=False):
    if engine == "unsloth":
        triton = util.find_spec("triton")
        if triton and triton.origin:
            cc = Path(triton.origin).parent / "runtime/tcc/tcc.exe"
            if cc.is_file():
                os.environ.setdefault("CC", str(cc))
        os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
        os.environ.setdefault("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")
        os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(Path(__file__).resolve().parents[1]/"build/unsloth_cache"))
        from unsloth import FastLanguageModel
        row["unsloth"] = metadata.version("unsloth")
    import torch
    import bitsandbytes as bnb
    import transformers
    import peft
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.adapter_seed)
    quant = transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=False)
    opts = dict(local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant)
    adapter = dict(r=4, lora_alpha=4, lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"])
    torch.cuda.synchronize()
    begin = perf_counter()
    if engine == "unsloth":
        model, _ = FastLanguageModel.from_pretrained(
            model_name=str(args.base.resolve()), use_exact_model_name=True, load_in_4bit=True,
            max_seq_length=max(512, args.length), use_gradient_checkpointing=args.capacity, **opts)
        model = FastLanguageModel.get_peft_model(model, **adapter, use_gradient_checkpointing=args.capacity,
                                                  random_state=args.adapter_seed)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(args.base, attn_implementation="sdpa", **opts)
        model.requires_grad_(False)
        model = peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", **adapter))
    torch.cuda.synchronize()
    row.update(model_load_s=perf_counter()-begin, tuning_s=None)
    if args.capacity and engine == "torch":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False,
                                                                          "preserve_rng_state": False})
    model.config.use_cache = False
    model.train()
    if bool(model.is_gradient_checkpointing) != args.capacity:
        raise ValueError("Gradient checkpointing differs from the requested workload")
    quantized = [m.weight.quant_state for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if (len(quantized) != 7*config["num_hidden_layers"]
            or any(q.quant_type != "nf4" or q.blocksize != 64 or q.nested for q in quantized)):
        raise ValueError(f"Expected seven NF4-64 projections per layer without nested scales, saw {len(quantized)}")
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    rng, digest = np.random.default_rng(args.adapter_seed), sha256()
    for key, size in specs(shape(config, args.batch, args.length, 4)):
        if ".lora_" in key:
            p = params["base_model.model." + key.replace(".weight", ".default.weight")]
            values = initial(key, size, rng, 0.02)
            p.data.copy_(torch.from_numpy(values))
            digest.update(p.detach().cpu().numpy().tobytes())
    if (len(params) != 4*config["num_hidden_layers"] or any(p.dtype != torch.float32 for p in params.values())
            or any(p.device.type != "cuda" for p in model.parameters())):
        raise ValueError("Expected FP32 adapters and all model parameters on CUDA")
    row.update(torch=str(torch.__version__), peft=peft.__version__, transformers=transformers.__version__,
               bitsandbytes=bnb.__version__, projections=len(quantized), initial_sha256=digest.hexdigest(),
               trainable=sum(p.numel() for p in params.values()), checkpointing=model.is_gradient_checkpointing)
    opt = torch.optim.AdamW(params.values(), lr=1.e-4, weight_decay=0.01, fused=True)
    lm = model.get_base_model()

    def update(a, b):
        opt.zero_grad(set_to_none=True)
        ids = torch.from_numpy(a).cuda()
        labels = torch.from_numpy(b).cuda().flatten()
        h = lm.model(input_ids=ids, use_cache=False).last_hidden_state
        if args.capacity:
            # Same 256-position head tiles and global supervised-token mean as Swage.
            total = (labels != -100).sum()
            grad = torch.empty_like(h)
            loss = h.new_zeros((), dtype=torch.float32)
            for start in range(0, h.size(1), 256):
                ix = slice(start, start + 256)
                part = h[:, ix].detach().requires_grad_(True)
                scores = lm.lm_head(part).float().flatten(0, 1)
                value = torch.nn.functional.cross_entropy(scores, labels[ix], reduction="sum") / total
                value.backward()
                grad[:, ix].copy_(part.grad)
                loss.add_(value.detach())
                del scores, value
            h.backward(grad)
            opt.step()
            return loss.item()
        logits = lm.lm_head(h).float().flatten(0, 1)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
        return loss.item()

    torch.cuda.synchronize()
    if with_optimizer:
        return model, update, torch, opt, params
    return model, update, torch


def worker(args, engine, pipe, started):
    row = {}
    try:
        config = read_config(args.base)
        monitor = Monitor()
        if args.packed_text:
            data = PackedText(args, config)
            row["heldout_sha256"] = data.test_hash
        else:
            data = Capacity(args, config) if args.capacity else Feedback(args)
        if args.steps >= 256 and not args.packed_text:
            data.steps.update(range(256, args.steps, 256))
        row["labelled_tokens"] = sum(int(np.count_nonzero(y != -100)) for x, y in data.train)
        row.update(batches_sha256=data.digest.hexdigest(), validation=data.history, seconds=[], losses=[],
                   update_start_s=[], update_cpu_s=[])
        if engine == "swage":
            torch = None
            begin = perf_counter()
            model = Decoder(config, args.batch, args.length, rank=4, bf16=True, flash=True,
                            nf4=True, base=args.base, graph=args.graph, seed=args.adapter_seed, kernel_cache=args.kernel_cache,
                            nf4_cache=args.nf4_cache, _source=args.source,
                            host_layers=args.host_layers, async_checkpoints=args.async_checkpoints,
                            host_embeddings=args.host_embeddings, stream_embeddings=args.stream_embeddings,
                            backend=args.backend, workspace_mib=args.workspace_mib,
                            experimental_gate=args.experimental_gate,
                            checkpoint_blocks=args.checkpoint_blocks, activation_storage=args.storage)
            row["model_load_s"] = perf_counter()-begin
            update = model.run
            begin = perf_counter()
            plans = 0 if args.no_tune else model.tune()
            row["tuning_s"] = perf_counter()-begin
            digest = sha256()
            for k in model.names:
                digest.update(model.read(k).tobytes())
            row.update(activation_storage=args.storage, buffer_bytes=model.buffer_bytes, plans=plans,
                       attention=model.attention, checkpointing=args.checkpoint_blocks,
                       initial_sha256=digest.hexdigest(), trainable=model.count,
                       projections=model.nf4_count, torch_imported="torch" in sys.modules)
        else:
            model, update, torch = reference(args, engine, config, row)
        args.source.verify(args.base)
        row["ready_s"] = perf_counter()-started
        data.evaluate(model, 0, torch)
        selection = Selection(args.select_by, model, torch) if args.test_size else None
        for step, (x, y) in enumerate(data.train, 1):
            cpu = process_time()
            begin = perf_counter()
            if args.trace and step == args.steps:
                value, row["last_update_ms"] = update(x, y, trace=True)
                row["projection_ms"] = model.projection_ms
            else:
                value = update(x, y)
            row["seconds"].append(perf_counter()-begin)
            row["update_start_s"].append(begin-started)
            row["update_cpu_s"].append(process_time()-cpu)
            if step == 1:
                row["first_update_s"] = row["seconds"][0]
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite training loss at {step}")
            row["losses"].append(value)
            data.evaluate(model, step, torch)
            if selection and step in data.steps:
                selection.consider(data.history[-1])
            if args.capacity:
                pipe.send(dict(completed_update=dict(step=step, seconds=row["seconds"][-1],
                                                    start_s=begin-started, loss=float(value))))
                print(engine, "step", step, "seconds", round(row["seconds"][-1], 3), flush=True)
            elif step % 32 == 0 or step in data.steps:
                print(engine, step, round(value, 5), round(data.history[-1]["macro_f1"], 5) if data.history else "", flush=True)
        if selection:
            row["test"] = selection.finish(data, args.steps)
        row["live_bytes"] = monitor.used()
        if sys.platform == "win32" and util.find_spec("psutil") is not None:
            import psutil
            memory = psutil.Process().memory_info()
            row.update(host_working_set_bytes=memory.rss, host_peak_working_set_bytes=memory.peak_wset)
        if torch is None:
            row["profile"] = model.profile
            model.close()
        pipe.send(row)
    except Exception:
        error = traceback.format_exc()
        row["error"] = error.replace(str(Path.home()), "~")
        row["oom"] = any(msg in error.lower() for msg in ("out of memory", "memory allocation", "alloc_failed"))
        pipe.send(row)
    finally:
        pipe.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("vsfc", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--base-revision", required=True)
    p.add_argument("--round", type=int, default=0, help="Round number for a rotated comparison")
    p.add_argument("--slot", type=int, choices=[1, 2, 3], help="Engine position in this round")
    p.add_argument("--engine", choices=["swage", "torch", "unsloth"], required=True)
    p.add_argument("--seed", type=int, default=19, help="Prompt order or random token seed")
    p.add_argument("--adapter-seed", type=int, default=42)
    p.add_argument("--checkpoint-blocks", action="store_true", help="Use BF16 block checkpoints for native supervised runs")
    p.add_argument("--host-checkpoints", action="store_true", help="Offload BF16 block checkpoints to pinned RAM")
    p.add_argument("--test-size", type=int, default=0, help="Score two checkpoints on separate UIT-VSFC test prompts")
    p.add_argument("--select-by", choices=("loss", "macro_f1"), default="loss")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--length", type=int, default=48)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--validation-size", type=int, default=256)
    p.add_argument("--kernel-cache", type=Path)
    p.add_argument("--nf4-cache", type=Path)
    p.add_argument("--no-tune", action="store_true", help="Skip Swage projection tuning for an ablation")
    p.add_argument("--backend", choices=BACKENDS, default="auto", help="Pin Swage attention for an ablation")
    p.add_argument("--host-layers", type=int, default=0, help="Prefetch NF4 codes from RAM for the first N blocks")
    p.add_argument("--async-checkpoints", action="store_true", help="Overlap host checkpoint copies with compute")
    p.add_argument("--stream-embeddings", action="store_true")
    p.add_argument("--host-embeddings", action="store_true", help="Run the native embedding offload ablation")
    p.add_argument("--experimental-gate", type=int, choices=[64, 192], default=0, nargs="?", const=64,
                   help="Tile rows for the experimental WMMA NF4 gate/up pair")
    p.add_argument("--packed-text", action="store_true", help="Use real language modeling batches with --capacity")
    p.add_argument("--capacity", action="store_true", help="Use batch one, checkpoints and random data. Pass - for vsfc")
    p.add_argument("--trace", action="store_true", help="Instrument the final eager Swage update with CUDA events")
    p.add_argument("--graph", action="store_true", help="Enable Swage CUDA graph replay for a separate ablation")
    p.add_argument("--workspace-mib", type=int, help="Pin the native SDPA workspace limit in MiB")
    p.add_argument("--max-shared-mib", type=int, default=0,
                   help="Stop a worker after 10 seconds above this WDDM shared memory limit. Zero disables it.")
    args = p.parse_args()
    if args.stream_embeddings:
        args.host_embeddings = True
    if (args.async_checkpoints or args.host_layers) and args.engine != "swage":
        p.error("Async checkpoints and host layers require swage")
    if args.async_checkpoints and not args.host_checkpoints:
        p.error("--async-checkpoints requires --host-checkpoints")
    if args.packed_text and not args.capacity:
        p.error("--packed-text requires --capacity")
    if args.checkpoint_blocks and args.engine != "swage":
        p.error("--checkpoint-blocks is specific to native supervised runs")
    args.checkpoint_blocks = args.checkpoint_blocks or args.capacity
    if args.host_checkpoints and (args.engine != "swage" or not args.checkpoint_blocks):
        p.error("--host-checkpoints needs native block checkpointing")
    args.storage = "bf16-host" if args.host_checkpoints else ("bf16" if args.checkpoint_blocks else "gpu")
    if not 0 <= args.adapter_seed < 2**32 or args.seed < 0:
        p.error("Use nonnegative seeds and an adapter seed below 2**32")
    if args.test_size and (args.capacity or args.test_size < 0 or args.batch < 1 or args.test_size % args.batch):
        p.error("Use complete test batches for a supervised run")
    if not args.test_size and args.select_by != "loss":
        p.error("--select-by requires --test-size")
    if args.nf4_cache is not None and args.engine != "swage":
        p.error("--nf4-cache requires swage")
    if args.workspace_mib is not None and (args.engine != "swage" or not 0 <= args.workspace_mib < 2**31):
        p.error("A workspace cap requires swage and a nonnegative 32-bit limit")
    if args.max_shared_mib < 0:
        p.error("Shared memory limit must be nonnegative")
    if args.capacity:
        args.batch = 1
        args.validation_size = 0
        if args.length <= 256:
            p.error("Capacity runs require more than 256 positions")
    if (args.output.exists() or args.steps < 5 or min(args.length, args.batch) < 1
            or (not args.capacity and (args.validation_size < 1 or args.validation_size % args.batch
                                       or args.batch*args.length > 256))
            or ((args.graph or args.trace or args.host_embeddings or args.no_tune or args.backend != "auto") and args.engine != "swage") or (args.trace and args.graph)):
        p.error("Use a new path, at least five updates, full validation batches and at most 256 positions")
    if args.experimental_gate and (args.engine != "swage" or args.host_embeddings):
        p.error("The experimental gate requires Swage with GPU embeddings")
    if args.round < 0 or bool(args.round) != bool(args.slot):
        p.error("Specify both a positive round and slot for a rotated comparison")
    begin = perf_counter()
    args.source = WeightSource(args.base)
    weights = args.source.digest
    hash_s = perf_counter()-begin
    monitor = Monitor()
    row = run(args, args.engine, monitor, target=worker)
    row.update(round=args.round, slot=args.slot, source_hash_s=hash_s)
    report = dict(source_sha256=weights, optimizer="AdamW", betas=[0.9, 0.999], eps=1.e-8, weight_decay=0.01,
                  adapter_dtype="float32", targets=["q_proj", "v_proj"], alpha=4, dropout=0.,
                  checkpoint_blocks=args.checkpoint_blocks, warmup=4, model=args.base.name, base_revision=args.base_revision, gpu=monitor.name, engine=args.engine,
                  quantization="NF4", block_size=64, double_quant=False, bf16=True, rank=4, lr=1.e-4,
                  dataset="UIT-VSFC", dataset_revision=REVISION, labels=LABELS, seed=args.seed, adapter_seed=args.adapter_seed,
                  steps=args.steps, batch=args.batch, length=args.length, validation_size=args.validation_size,
                  graph=args.graph, result=row)
    if args.test_size:
        report.update(test_size=args.test_size, select_by=args.select_by)
    if args.experimental_gate:
        report["experimental_gate"] = args.experimental_gate
    if args.workspace_mib is not None:
        report["requested_workspace_mib"] = args.workspace_mib
    if args.no_tune:
        report["no_tune"] = True
    if args.backend != "auto":
        report["requested_backend"] = args.backend
    if args.host_layers:
        report["host_layers"] = args.host_layers
    if args.async_checkpoints:
        report["async_checkpoints"] = True
    if args.host_embeddings:
        report["host_embeddings"] = True
    if args.stream_embeddings:
        report["stream_embeddings"] = True
    if args.host_checkpoints:
        report["host_checkpoints"] = True
    if args.capacity:
        report.update(dataset="random", dataset_revision=None, labels=None, checkpoint_blocks=True, head_chunk=256)
    if args.packed_text:
        report.update(dataset="UIT-VSFC-text", dataset_revision=REVISION,
                      heldout_tokens=max(1, 8192 // args.length)*args.length)
    if "error" not in row:
        row["examples_s"] = args.batch*args.steps/row["updates_s"]
        row["labelled_tokens_s"] = row["labelled_tokens"]/row["updates_s"]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if "error" in row:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
