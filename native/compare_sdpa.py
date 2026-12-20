"""Isolated BF16 LoRA runs with a device-wide memory sampler (one Windows GPU)."""
import argparse
import ctypes as ct
import json
import multiprocessing as mp
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
import traceback

import numpy as np
from decoder import BACKENDS, Decoder, read_config


class Memory(ct.Structure):
    _fields_ = [(k, ct.c_ulonglong) for k in ("total", "free", "used")]


class DedicatedMemory:
    """Optional WDDM process counter, independent of other desktop applications."""

    class Item(ct.Structure):
        _fields_ = [("name", ct.c_wchar_p), ("status", ct.c_uint), ("value", ct.c_longlong)]

    def __init__(self, counter="Dedicated Usage", group="GPU Process Memory"):
        self.pdh = ct.WinDLL("pdh.dll")
        self.query, self.counter = ct.c_void_p(), ct.c_void_p()
        self.enabled = False
        if not self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            path = rf"\{group}(*)\{counter}"
            self.enabled = not self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(self.counter))

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)

    def values(self):
        if not self.enabled or self.pdh.PdhCollectQueryData(self.query):
            return None
        n, count = ct.c_uint(), ct.c_uint()
        # PDH_FMT_LARGE. The set of active processes can change between calls.
        args = self.counter, 0x400, ct.byref(n), ct.byref(count)
        fetch = self.pdh.PdhGetFormattedCounterArrayW
        fetch(*args, None)
        if not n.value:
            return None
        data = ct.create_string_buffer(n.value)
        if fetch(*args, data):
            return None
        items = ct.cast(data, ct.POINTER(self.Item))
        # Copy the values before the PDH buffer goes out of scope.
        return [(i.name, i.value) for i in items[:count.value] if i.status in (0, 1) and i.name]

    def sample(self, pid):
        prefix = f"pid_{pid}_"
        sizes = [value for name, value in self.values() or [] if name.startswith(prefix)]
        return sum(sizes) if sizes else None


class EngineActivity(DedicatedMemory):
    """Busiest WDDM engine per group, without publishing process identifiers."""

    def __init__(self):
        super().__init__("Utilization Percentage", "GPU Engine")

    def sample(self, pid):
        counters = self.values()
        if not counters:
            return {}
        prefix = f"pid_{pid}_"
        own = []
        other = []
        for name, pct in counters:
            if name.startswith("pid_") and 0 <= pct <= 100:
                (own if name.startswith(prefix) else other).append(pct)
        return dict(worker_engine_pct=max(own, default=None), other_engine_pct=max(other, default=None))


class Monitor:
    def __init__(self):
        self.lib = ct.WinDLL("nvml.dll")
        self.check(self.lib.nvmlInit_v2())
        count = ct.c_uint()
        self.check(self.lib.nvmlDeviceGetCount_v2(ct.byref(count)))
        if count.value != 1:
            raise RuntimeError("Select a single physical GPU for this device-wide benchmark")
        self.gpu = ct.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.gpu)))
        name = ct.create_string_buffer(128)
        self.check(self.lib.nvmlDeviceGetName(self.gpu, name, len(name)))
        self.name = name.value.decode()

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML error {code}")

    def telemetry(self):
        class Utilization(ct.Structure):
            _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]

        def read(symbol, *args):
            fn = getattr(self.lib, "nvmlDeviceGet"+symbol, None)
            out = ct.c_uint()
            if fn and not fn(self.gpu, *args, ct.byref(out)):
                return out.value

        load = Utilization()
        ok = self.lib.nvmlDeviceGetUtilizationRates(self.gpu, ct.byref(load)) == 0
        return dict(gpu_pct=load.gpu if ok else None, memory_pct=load.memory if ok else None,
                    sm_mhz=read("ClockInfo", 1), memory_mhz=read("ClockInfo", 2),
                    power_mw=read("PowerUsage"), temperature_c=read("Temperature", 0))

    def used(self):
        mem = Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu, ct.byref(mem)))
        return mem.used


def worker(args, backend, pipe, start_time):
    timing = {"start": start_time, "spawn_import_s": perf_counter() - start_time}
    try:
        config = read_config(args.base)
        feedback = None
        if args.vsfc:
            from quality import Feedback
            feedback = Feedback(args)
            batches = feedback.train
        else:
            rng = np.random.default_rng(19)
            batches = []
            for i in range(args.steps):
                tokens = rng.integers(0, config["vocab_size"], (1, args.length+1), dtype=np.int64)
                labels = tokens[:, 1:].copy()
                labels[:, :i % 4] = -100
                batches.append((tokens[:, :-1].copy(), labels))
        monitor = Monitor()
        if backend == "torch":
            import torch
            import transformers
            import peft
            from compare_lm import torch_trial
            transformers.utils.logging.disable_progress_bar()
            torch.backends.cuda.matmul.allow_tf32 = False
            live = []
            timing["pre_model_s"] = perf_counter() - start_time
            with torch.cuda.stream(torch.cuda.Stream()):
                result = torch_trial("torch_checkpoint_graph", args.base, config, 4, batches,
                                     None, None, 1.e-4, True, lambda: live.append(monitor.used()), timing, feedback)
            result.update(live_bytes=live[0], torch=str(torch.__version__), cuda=torch.version.cuda,
                          transformers=transformers.__version__, peft=peft.__version__,
                          cudnn=torch.backends.cudnn.version())
        else:
            storage = {"offload": "host", "compact": "bf16", "cached": "bf16"}.get(backend, "gpu")
            timing["pre_model_s"] = perf_counter() - start_time
            with Decoder(config, args.batch, args.length, rank=4, base=args.base, lr=1.e-4, bf16=True,
                         flash=True, checkpoint_blocks=True, backend=backend if storage == "gpu" else "auto",
                         activation_storage=storage, workspace_mib=args.workspace_mib,
                         kernel_cache=args.kernel_cache) as model:
                start = perf_counter()
                timing["load_s"] = start - start_time - timing["pre_model_s"] - model.setup_s
                plans = model.tune()
                tune_s = perf_counter()-start
                if backend == "cached" and (model.profile["cache"] != "hit" or not model.projection_hits):
                    raise RuntimeError("No matching projection cache. Run compact first with the same cache directory.")
                if feedback:
                    feedback.evaluate(model, 0)
                timing["ready_s"] = perf_counter() - start_time
                losses, times = [], []
                for x, y in batches:
                    start = perf_counter()
                    losses.append(model.run(x, y))
                    times.append(perf_counter()-start)
                    if len(times) == 1:
                        timing["first_update_s"] = perf_counter() - start_time
                    if feedback:
                        feedback.evaluate(model, len(times))
                timing.update(model.profile)
                result = dict(attention=model.attention, buffer_bytes=model.buffer_bytes,
                              activation_storage=storage, setup_s=model.setup_s, plans=plans,
                              tuning_s=tune_s, losses=losses, seconds=times, live_bytes=monitor.used(),
                              torch_imported="torch" in sys.modules)
        if feedback:
            result.update(validation=feedback.history, batches_sha256=feedback.digest.hexdigest())
        timing.pop("start")
        result["startup"] = timing
        pipe.send(result)
    except Exception:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


class SharedBudget:
    """A missing or low reading resets the sustained over-budget interval."""
    def __init__(self, mib):
        self.limit = mib * (1 << 20)
        self.since = None

    def exceeded(self, now, usage):
        if not self.limit or usage is None or usage <= self.limit:
            self.since = None
        elif self.since is None:
            self.since = now
        return self.since is not None and now - self.since >= 10


def run(args, backend, monitor, target=worker):
    # Keep the sampler outside the training process. Each new interpreter
    # gets a clean CUDA context and its own set of cuDNN DLLs.
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    dedicated = DedicatedMemory()
    shared = DedicatedMemory('Shared Usage')
    activity = EngineActivity()
    per_process, shared_bytes, telemetry = [], [], []
    sleep(0.5)
    before = peak = monitor.used()
    background = monitor.telemetry()
    start = perf_counter()
    process = ctx.Process(target=target, args=(args, backend, send, start))
    process.start()
    send.close()
    samples = 0
    next_sample = start
    budget = SharedBudget(getattr(args, "max_shared_mib", 0))
    progress = []
    while True:
        if recv.poll(0.01) or not process.is_alive():
            try:
                message = recv.recv()
            except (EOFError, OSError):
                row = dict(error="Worker exited without returning results", partial_steps=progress)
                break
            if "completed_update" not in message:
                row = message
                break
            progress.append(message["completed_update"])
            continue
        current = monitor.used()
        peak = max(peak, current)
        samples += 1
        if perf_counter() >= next_sample:
            size = dedicated.sample(process.pid)
            if size is not None:
                per_process.append(size)
            usage = shared.sample(process.pid)
            if usage is not None:
                shared_bytes.append(usage)
            if not telemetry or perf_counter()-start-telemetry[-1]["elapsed_s"] >= 1:
                telemetry.append(dict(elapsed_s=perf_counter()-start, device_bytes=current,
                                      dedicated_bytes=size, shared_bytes=usage,
                                      **monitor.telemetry(), **activity.sample(process.pid)))
            if budget.exceeded(perf_counter(), usage):
                process.terminate()
                row = dict(error="Worker exceeded the shared memory budget for 10 seconds",
                           shared_limit_bytes=budget.limit, partial_steps=progress, oom=False)
                break
            next_sample = perf_counter() + 0.1
    dedicated.close()
    shared.close()
    activity.close()
    process.join()
    recv.close()
    row.update(exit_code=process.exitcode, wall_s=perf_counter()-start,
               start_bytes=before, samples=samples, dedicated_samples=len(per_process),
               background=background, telemetry=telemetry, shared_samples=len(shared_bytes),
               shared_peak_bytes=max(shared_bytes, default=None),
               dedicated_peak_bytes=max(per_process, default=None),
               sampled_peak_delta_bytes=max(peak, row.get("live_bytes", 0))-before)
    if process.exitcode or "error" in row:
        row.setdefault("error", "Worker failed")
        print(backend, row["error"], flush=True)
    else:
        row["resident_delta_bytes"] = row["live_bytes"]-before
        row["warm_tokens_s"] = args.batch*args.length/median(row["seconds"][4:])
        row["updates_s"] = sum(row["seconds"])
        print(backend, row.get("attention", {}).get("selected"), row["warm_tokens_s"],
              row["resident_delta_bytes"]/2**30, row["sampled_peak_delta_bytes"]/2**30, flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--base-revision", required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--workspace-mib", type=int, default=256)
    p.add_argument("--engines", nargs="+", choices=["torch", "offload", "compact", "cached", *BACKENDS], default=["torch", "auto"])
    p.add_argument("--kernel-cache", type=Path, help="Use a dedicated directory for repeatable cache experiments")
    p.add_argument("--vsfc", type=Path, help="UIT-VSFC folder. Score 256 held-out prompts at three checkpoints")
    args = p.parse_args()
    args.batch = 4 if args.vsfc else 1
    if "cached" in args.engines and args.kernel_cache is None:
        p.error("Use --kernel-cache for a cached run")
    if (args.output.exists() or args.steps < 5 or args.rounds < 1 or args.length < 4
            or len(set(args.engines)) != len(args.engines) or (not args.vsfc and "torch" not in args.engines)):
        p.error("Provide a new output, PyTorch control, distinct engines and at least five steps")
    monitor = Monitor()
    report = dict(model=args.base.name, base_revision=args.base_revision, gpu=monitor.name,
                  steps=args.steps, length=args.length, rank=4, batch=args.batch, bf16=True,
                  checkpoint_blocks=True, seed=19, lr=1.e-4, warmup=4, loss_tolerance=0.1,
                  poll_interval_ms=10, workspace_mib=args.workspace_mib, trials=[])
    if args.vsfc:
        from quality import REVISION, LABELS
        report.update(dataset="UIT-VSFC", dataset_revision=REVISION, labels=LABELS, loss_tolerance=None)
    for r in range(args.rounds):
        trial = {}
        report["trials"].append(trial)
        for name in args.engines[::1 if r%2 == 0 else -1]:
            trial[name] = run(args, name, monitor)
            if args.vsfc and len({r["batches_sha256"] for r in trial.values() if "batches_sha256" in r}) > 1:
                raise ValueError("Mismatched training or validation batches")
            if "losses" in trial.get("torch", {}):
                ref = np.asarray(trial["torch"]["losses"])
                for row in trial.values():
                    if "losses" in row:
                        row["max_abs_loss_delta"] = float(np.abs(ref-row["losses"]).max())
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if any("error" in row or (not args.vsfc and row.get("max_abs_loss_delta", 1) > report["loss_tolerance"])
           for trial in report["trials"] for row in trial.values()):
        raise SystemExit("Engine failure or absolute loss mismatch. Inspect saved results.")


if __name__ == "__main__":
    main()
