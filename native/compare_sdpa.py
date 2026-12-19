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

    def __init__(self):
        self.pdh = ct.WinDLL("pdh.dll")
        self.query, self.counter = ct.c_void_p(), ct.c_void_p()
        self.enabled = False
        if not self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            path = r"\GPU Process Memory(*)\Dedicated Usage"
            self.enabled = not self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(self.counter))

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)

    def sample(self, pid):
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
        prefix = f"pid_{pid}_"
        sizes = [i.value for i in items[:count.value] if i.status in (0, 1) and i.name.startswith(prefix)]
        return sum(sizes) if sizes else None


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

    def used(self):
        mem = Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu, ct.byref(mem)))
        return mem.used


def worker(args, backend, pipe):
    try:
        config = read_config(args.base)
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
            with torch.cuda.stream(torch.cuda.Stream()):
                result = torch_trial("torch_checkpoint_graph", args.base, config, 4, batches,
                                     None, None, 1.e-4, True, lambda: live.append(monitor.used()))
            result.update(live_bytes=live[0], torch=str(torch.__version__), cuda=torch.version.cuda,
                          transformers=transformers.__version__, peft=peft.__version__,
                          cudnn=torch.backends.cudnn.version())
        else:
            storage = {"offload": "host", "compact": "bf16"}.get(backend, "gpu")
            with Decoder(config, 1, args.length, rank=4, base=args.base, lr=1.e-4, bf16=True,
                         flash=True, checkpoint_blocks=True, backend=backend if storage == "gpu" else "auto",
                         activation_storage=storage, workspace_mib=args.workspace_mib) as model:
                start = perf_counter()
                plans = model.tune()
                tune_s = perf_counter()-start
                losses, times = [], []
                for x, y in batches:
                    start = perf_counter()
                    losses.append(model.run(x, y))
                    times.append(perf_counter()-start)
                result = dict(attention=model.attention, buffer_bytes=model.buffer_bytes,
                              activation_storage=storage, setup_s=model.setup_s, plans=plans,
                              tuning_s=tune_s, losses=losses, seconds=times, live_bytes=monitor.used(),
                              torch_imported="torch" in sys.modules)
        pipe.send(result)
    except Exception:
        pipe.send(dict(error=traceback.format_exc()))
    finally:
        pipe.close()


def run(args, backend, monitor):
    # Keep the sampler outside the training process. Each new interpreter
    # gets a clean CUDA context and its own set of cuDNN DLLs.
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(args, backend, send))
    dedicated = DedicatedMemory()
    per_process = []
    sleep(0.5)
    before = peak = monitor.used()
    start = perf_counter()
    process.start()
    send.close()
    samples = 0
    next_sample = start
    while not recv.poll(0.01) and process.is_alive():
        peak = max(peak, monitor.used())
        samples += 1
        if perf_counter() >= next_sample:
            size = dedicated.sample(process.pid)
            if size is not None:
                per_process.append(size)
            next_sample = perf_counter() + 0.1
    dedicated.close()
    try:
        row = recv.recv()
    except EOFError:
        row = dict(error="Worker exited without returning results")
    process.join()
    recv.close()
    row.update(exit_code=process.exitcode, wall_s=perf_counter()-start,
               start_bytes=before, samples=samples, dedicated_samples=len(per_process),
               dedicated_peak_bytes=max(per_process, default=None),
               sampled_peak_delta_bytes=max(peak, row.get("live_bytes", 0))-before)
    if process.exitcode or "error" in row:
        row.setdefault("error", "Worker failed")
        print(backend, row["error"], flush=True)
    else:
        row["resident_delta_bytes"] = row["live_bytes"]-before
        row["warm_tokens_s"] = args.length/median(row["seconds"][4:])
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
    p.add_argument("--engines", nargs="+", choices=["torch", "offload", "compact", *BACKENDS], default=["torch", "auto"])
    args = p.parse_args()
    if (args.output.exists() or args.steps < 5 or args.rounds < 1 or args.length < 4
            or len(set(args.engines)) != len(args.engines) or "torch" not in args.engines):
        p.error("Provide a new output, PyTorch control, distinct engines and at least five steps")
    monitor = Monitor()
    report = dict(model=args.base.name, base_revision=args.base_revision, gpu=monitor.name,
                  steps=args.steps, length=args.length, rank=4, batch=1, bf16=True,
                  checkpoint_blocks=True, seed=19, lr=1.e-4, warmup=4, loss_tolerance=0.1,
                  poll_interval_ms=10, workspace_mib=args.workspace_mib, trials=[])
    for r in range(args.rounds):
        trial = {}
        report["trials"].append(trial)
        for name in args.engines[::1 if r%2 == 0 else -1]:
            trial[name] = run(args, name, monitor)
            if "losses" in trial.get("torch", {}):
                ref = np.asarray(trial["torch"]["losses"])
                for row in trial.values():
                    if "losses" in row:
                        row["max_abs_loss_delta"] = float(np.abs(ref-row["losses"]).max())
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if any("error" in row or row.get("max_abs_loss_delta", 1) > report["loss_tolerance"]
           for trial in report["trials"] for row in trial.values()):
        raise SystemExit("Engine failure or absolute loss mismatch. Inspect saved results.")


if __name__ == "__main__":
    main()
