"""Reproducible Phase 1-10 X Showcase benchmark suite for swage on RTX 3060 12 GB."""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = pathlib.Path(os.environ.get("SWAGE_REPO_ROOT") or pathlib.Path(__file__).resolve().parents[1])
SWAGE_EXE = REPO_ROOT / "rust" / "target" / "release" / ("swage.exe" if os.name == "nt" else "swage")
SWAGE_DLL = REPO_ROOT / "build" / "native" / ("swage_native.dll" if os.name == "nt" else "libswage_native.so")
OUT_JSON = REPO_ROOT / "benchmarks" / "x_showcase_2026_12.json"
TEMP_ROOT = pathlib.Path(os.environ.get("SWAGE_BENCH_TMP") or (pathlib.Path(tempfile.gettempdir()) / "swage-x-bench-tmp"))

MODEL_4B = os.environ.get("SWAGE_MODEL_4B", "Qwen/Qwen3.5-4B")
MODEL_08B = os.environ.get("SWAGE_MODEL_08B", "Qwen/Qwen3.5-0.8B")
MODEL_27B = os.environ.get("SWAGE_MODEL_27B", "unsloth/Qwen3.5-27B-GGUF:Q4_K_M")
MODEL_35B = os.environ.get("SWAGE_MODEL_35B", "unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M")


def query_gpu_used_mib() -> int:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(output.splitlines()[0].strip())
    except Exception:
        return 0


def query_process_ram_gb(pid: int) -> float:
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).WorkingSet64",
            ],
            text=True,
            timeout=5,
        ).strip()
        return round(int(output) / (1024.0**3), 3) if output else 0.0
    except Exception:
        return 0.0


class ResourceSampler:
    def __init__(self, pid: int | None = None) -> None:
        self.pid = pid
        self.peak_vram_mib = query_gpu_used_mib()
        self.peak_ram_gb = 0.0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop_event.set()
        self._thread.join(timeout=3)
        return {
            "peak_vram_mib": self.peak_vram_mib,
            "peak_ram_gb": round(self.peak_ram_gb, 3),
        }

    def _run(self) -> None:
        while not self._stop_event.is_set():
            current_vram = query_gpu_used_mib()
            if current_vram > self.peak_vram_mib:
                self.peak_vram_mib = current_vram
            if self.pid is not None:
                current_ram = query_process_ram_gb(self.pid)
                if current_ram > self.peak_ram_gb:
                    self.peak_ram_gb = current_ram
            time.sleep(0.4)


def post_json(base_url: str, path: str, payload: dict, timeout_s: int = 240) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return body, elapsed_ms


def post_sse_ttft(base_url: str, path: str, payload: dict, timeout_s: int = 240) -> dict:
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["stream_options"] = {"include_usage": True}
    data = json.dumps(stream_payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token_ms: float | None = None
    chunks: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body_text = line[5:].strip()
            if body_text == "[DONE]":
                break
            parsed = json.loads(body_text)
            if parsed.get("usage"):
                usage = parsed["usage"]
            choices = parsed.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                token_piece = delta.get("content") or ""
                if token_piece:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - started) * 1000.0
                    chunks.append(token_piece)
    total_ms = (time.perf_counter() - started) * 1000.0
    completion_text = "".join(chunks)
    completion_tokens = usage.get("completion_tokens", 0)
    decode_ms = max(1.0, total_ms - (first_token_ms or total_ms))
    decode_tps = (completion_tokens - 1) / (decode_ms / 1000.0) if completion_tokens > 1 else 0.0
    cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    return {
        "ttft_ms": round(first_token_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "decode_tok_s": round(decode_tps, 2),
        "text": completion_text.strip()[:160],
    }


def wait_server_health(proc: subprocess.Popen, base_url: str, timeout_s: int = 180) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            stderr_text = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"swage serve exited ({proc.returncode}): {stderr_text[-1200:]}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
                data = json.loads(response.read().decode("utf-8"))
                if data.get("status") == "ok" or data.get("ok"):
                    return data
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"swage serve timed out after {timeout_s}s")


def stop_process(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def suite_1_binary_and_doctor() -> dict:
    print("\n=== Suite 1: Zero-Python Binary & Device Discovery ===")
    exe_mb = round(SWAGE_EXE.stat().st_size / (1024.0 * 1024.0), 2)
    dll_mb = round(SWAGE_DLL.stat().st_size / (1024.0 * 1024.0), 2)
    started = time.perf_counter()
    output = subprocess.check_output(
        [str(SWAGE_EXE), "doctor", "--lib", str(SWAGE_DLL), "--json"],
        text=True,
        timeout=60,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
    doctor = json.loads(output.strip().splitlines()[-1])
    result = {
        "exe_mb": exe_mb,
        "dll_mb": dll_mb,
        "total_mb": round(exe_mb + dll_mb, 2),
        "doctor_wall_ms": elapsed_ms,
        "doctor": doctor,
    }
    print(json.dumps(result, indent=2))
    return result


def write_tiny_sft_data(data_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [
        {"messages": [{"role": "user", "content": "What is the capital of Vietnam?"}, {"role": "assistant", "content": "Hanoi."}]},
        {"messages": [{"role": "user", "content": "Compute 12 + 30."}, {"role": "assistant", "content": "42."}]},
        {"messages": [{"role": "user", "content": "Name one systems language."}, {"role": "assistant", "content": "Rust."}]},
        {"messages": [{"role": "user", "content": "Short reply: sky color?"}, {"role": "assistant", "content": "Blue."}]},
        {"messages": [{"role": "user", "content": "What does GPU stand for?"}, {"role": "assistant", "content": "Graphics Processing Unit."}]},
        {"messages": [{"role": "user", "content": "Reverse abc."}, {"role": "assistant", "content": "cba."}]},
        {"messages": [{"role": "user", "content": "What is 6 * 7?"}, {"role": "assistant", "content": "42."}]},
        {"messages": [{"role": "user", "content": "State water formula."}, {"role": "assistant", "content": "H2O."}]},
    ]
    valid_rows = train_rows[:2]
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    train_path.write_text("\n".join(json.dumps(row) for row in train_rows) + "\n", encoding="utf-8")
    valid_path.write_text("\n".join(json.dumps(row) for row in valid_rows) + "\n", encoding="utf-8")
    return train_path, valid_path


def suite_2_training_and_export(train_path: pathlib.Path, valid_path: pathlib.Path) -> tuple[dict, pathlib.Path, pathlib.Path]:
    print("\n=== Suite 2: QLoRA Optimizer Compare & Zero-Python Export Chain ===")
    optim_results = {}
    adapter_dirs: dict[str, pathlib.Path] = {}
    for optim_name in ["adamw", "adamw8bit"]:
        out_dir = TEMP_ROOT / f"q4b_{optim_name}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        command = [
            str(SWAGE_EXE),
            "train",
            MODEL_4B,
            str(train_path),
            str(valid_path),
            str(out_dir),
            "--lib",
            str(SWAGE_DLL),
            "--length",
            "256",
            "--rank",
            "8",
            "--targets",
            "q_proj,v_proj",
            "--epochs",
            "1",
            "--lr",
            "1e-4",
            "--rslora",
            "--lr-schedule",
            "cosine",
            "--optim",
            optim_name,
            "--no-think",
            "--nf4",
        ]
        sampler = ResourceSampler()
        sampler.start()
        started = time.perf_counter()
        proc = subprocess.run(command, capture_output=True, text=True, timeout=300)
        elapsed_s = round(time.perf_counter() - started, 2)
        resources = sampler.stop()
        if proc.returncode != 0:
            raise RuntimeError(f"train {optim_name} failed: {proc.stderr[-1000:]}")
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        optim_results[optim_name] = {
            "wall_s": elapsed_s,
            "tokens_per_second": round(float(summary.get("tokens_per_second", 0.0)), 2),
            "best_loss": round(float(summary.get("best_loss", 0.0)), 5),
            "peak_vram_mib": resources["peak_vram_mib"],
        }
        adapter_dirs[optim_name] = out_dir / "best"
        print(f"  {optim_name}:", json.dumps(optim_results[optim_name]))

    # Full zero-Python chain on Qwen3.5-0.8B: train -> merge -> export-gguf -> generate
    chain_root = TEMP_ROOT / "chain_08b"
    train_out = chain_root / "run"
    merged_out = chain_root / "merged"
    gguf_out = chain_root / "model-q4_k_m.gguf"
    if chain_root.exists():
        shutil.rmtree(chain_root)
    chain_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(SWAGE_EXE), "train", MODEL_08B, str(train_path), str(valid_path), str(train_out),
            "--lib", str(SWAGE_DLL), "--length", "128", "--rank", "4", "--targets", "q_proj,v_proj",
            "--epochs", "1", "--lr", "1e-4", "--rslora", "--optim", "adamw8bit", "--no-think", "--nf4",
        ],
        capture_output=True, text=True, timeout=180,
    )
    train_s = round(time.perf_counter() - started, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"0.8B train failed: {proc.stderr[-800:]}")

    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(SWAGE_EXE), "merge", MODEL_08B, "--adapter", str(train_out / "best"),
            "--output", str(merged_out), "--dtype", "bf16", "--json",
        ],
        capture_output=True, text=True, timeout=180,
    )
    merge_s = round(time.perf_counter() - started, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"0.8B merge failed: {proc.stderr[-800:]}")

    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(SWAGE_EXE), "export-gguf", str(merged_out), str(gguf_out),
            "--quant", "q4_k_m", "--json",
        ],
        capture_output=True, text=True, timeout=240,
    )
    export_s = round(time.perf_counter() - started, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"0.8B export-gguf failed: {proc.stderr[-800:]}")
    gguf_mb = round(gguf_out.stat().st_size / (1024.0 * 1024.0), 2)

    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(SWAGE_EXE), "generate", str(gguf_out), "What is 6 * 7?",
            "--lib", str(SWAGE_DLL), "--max-new-tokens", "24", "--temperature", "0", "--json",
        ],
        capture_output=True, text=True, timeout=120,
    )
    gen_s = round(time.perf_counter() - started, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"0.8B exported GGUF generate failed: {proc.stderr[-800:]}")
    gen_json = json.loads(proc.stdout.strip().splitlines()[-1])
    chain_result = {
        "train_s": train_s,
        "merge_s": merge_s,
        "export_gguf_s": export_s,
        "exported_gguf_mb": gguf_mb,
        "generate_wall_s": gen_s,
        "decode_tok_s": round(float(gen_json.get("decode_tokens_per_second", 0.0)), 2),
        "sample_output": str(gen_json.get("text", "")).strip()[:120],
    }
    print("  0.8B chain:", json.dumps(chain_result))
    return (
        {"qwen35_4b_optim_compare": optim_results, "qwen35_08b_end_to_end_chain": chain_result},
        adapter_dirs["adamw"],
        adapter_dirs["adamw8bit"],
    )


def build_long_system_prompt() -> str:
    paragraph = (
        "CodePawl engineering handbook section: swage compiles Rust and native CUDA kernels "
        "into a standalone binary with zero Python or PyTorch runtime dependencies. It targets "
        "consumer NVIDIA GPUs with Ampere or newer architectures, streaming frozen NF4-64 weights "
        "or MoE experts from pinned host RAM when a model exceeds VRAM capacity. "
    )
    return (paragraph * 8).strip()


def suite_3_qwen4b_serving(adapter_a: pathlib.Path, adapter_b: pathlib.Path) -> dict:
    print("\n=== Suite 3: Qwen3.5-4B Serving (KV Quant, 3-Way Prefix Cache, Multi-LoRA, Embed/Rerank) ===")
    results: dict = {}
    long_system = build_long_system_prompt()
    port = 18110
    base_url = f"http://127.0.0.1:{port}"

    # 3A: bf16 vs q8_0 KV cache
    kv_compare = {}
    for kv_mode in ["bf16", "q8_0"]:
        sampler = ResourceSampler()
        sampler.start()
        proc = subprocess.Popen(
            [
                str(SWAGE_EXE), "serve", MODEL_4B, "--lib", str(SWAGE_DLL),
                "--kv-cache-quant", kv_mode, "--length", "2048", "--no-think",
                "--port", str(port), "--prefix-cache-slots", "4",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            wait_server_health(proc, base_url, 120)
            turn = post_sse_ttft(
                base_url,
                "/v1/chat/completions",
                {
                    "model": "Qwen3.5-4B",
                    "messages": [
                        {"role": "system", "content": long_system},
                        {"role": "user", "content": "Write one concise sentence explaining why zero-Python CUDA serving lowers cold-start latency."},
                    ],
                    "temperature": 0,
                    "max_tokens": 48,
                },
            )
            stats = sampler.stop()
            kv_compare[kv_mode] = {**turn, **stats}
            print(f"  KV {kv_mode}:", json.dumps(kv_compare[kv_mode]))
        finally:
            stop_process(proc)
            time.sleep(0.8)
    results["kv_cache_compare"] = kv_compare

    # 3B: 3-Way Prefix Cache TTFT (Cold vs Warm RAM vs Warm Disk across restart) + Embed/Rerank
    prefix_dir = TEMP_ROOT / "prefix_cache_4b"
    if prefix_dir.exists():
        shutil.rmtree(prefix_dir)
    prefix_dir.mkdir(parents=True, exist_ok=True)
    messages_t1 = [
        {"role": "system", "content": long_system},
        {"role": "user", "content": "Remember codename FALCON-9 and reply with exactly OK."},
    ]
    proc = subprocess.Popen(
        [
            str(SWAGE_EXE), "serve", MODEL_4B, "--lib", str(SWAGE_DLL),
            "--kv-cache-quant", "q8_0", "--length", "2048", "--no-think",
            "--prefix-cache-dir", str(prefix_dir), "--prefix-cache-slots", "4",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_server_health(proc, base_url, 120)
        cold_t1 = post_sse_ttft(
            base_url, "/v1/chat/completions",
            {"model": "Qwen3.5-4B", "messages": messages_t1, "temperature": 0, "max_tokens": 16},
        )
        messages_t2 = messages_t1 + [
            {"role": "assistant", "content": cold_t1["text"] or "OK"},
            {"role": "user", "content": "Now reply with exactly DONE."},
        ]
        warm_ram_t2 = post_sse_ttft(
            base_url, "/v1/chat/completions",
            {"model": "Qwen3.5-4B", "messages": messages_t2, "temperature": 0, "max_tokens": 16},
        )
        emb_body, emb_ms = post_json(
            base_url, "/v1/embeddings",
            {"model": "Qwen3.5-4B", "input": ["CUDA kernel optimization", "Rust zero-Python CLI"]},
        )
        rerank_body, rerank_ms = post_json(
            base_url, "/v1/rerank",
            {
                "model": "Qwen3.5-4B",
                "query": "CUDA kernel optimization",
                "documents": ["apple pie recipe", "GPU CUDA fused kernel throughput"],
            },
        )
        emb_norms = [
            round(math.sqrt(sum(float(element) ** 2 for element in item["embedding"])), 5)
            for item in emb_body["data"]
        ]
        results["embeddings"] = {
            "latency_ms": round(emb_ms, 1),
            "dim": len(emb_body["data"][0]["embedding"]),
            "norms": emb_norms,
        }
        results["rerank"] = {
            "latency_ms": round(rerank_ms, 1),
            "top_index": rerank_body["results"][0]["index"],
            "scores": [round(float(item["relevance_score"]), 4) for item in rerank_body["results"]],
        }
    finally:
        stop_process(proc)
        time.sleep(1.0)

    # Full restart -> Warm Disk (SWAGEKV1)
    proc = subprocess.Popen(
        [
            str(SWAGE_EXE), "serve", MODEL_4B, "--lib", str(SWAGE_DLL),
            "--kv-cache-quant", "q8_0", "--length", "2048", "--no-think",
            "--prefix-cache-dir", str(prefix_dir), "--prefix-cache-slots", "4",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_server_health(proc, base_url, 120)
        warm_disk_t3 = post_sse_ttft(
            base_url, "/v1/chat/completions",
            {"model": "Qwen3.5-4B", "messages": messages_t2, "temperature": 0, "max_tokens": 16},
        )
        saved_files = list(prefix_dir.glob("*.swagekv"))
        results["prefix_cache_3way"] = {
            "cold": cold_t1,
            "warm_ram": warm_ram_t2,
            "warm_disk_after_restart": warm_disk_t3,
            "disk_cache_files": len(saved_files),
        }
        print("  3-way prefix:", json.dumps(results["prefix_cache_3way"]))
    finally:
        stop_process(proc)
        time.sleep(0.8)

    # 3C: Live Multi-LoRA Swap
    proc = subprocess.Popen(
        [
            str(SWAGE_EXE), "serve", MODEL_4B, "--lib", str(SWAGE_DLL),
            "--kv-cache-quant", "q8_0", "--length", "512", "--no-think",
            "--adapter-spec", f"a={adapter_a}",
            "--adapter-spec", f"b={adapter_b}",
            "--model-name", "qwen4b",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_server_health(proc, base_url, 120)
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as response:
            models_list = json.loads(response.read().decode("utf-8"))
        swap_timings = []
        for model_tag in ["qwen4b", "qwen4b:a", "qwen4b:b", "qwen4b"]:
            body, elapsed_ms = post_json(
                base_url, "/v1/chat/completions",
                {
                    "model": model_tag,
                    "messages": [{"role": "user", "content": "Say hi in one word."}],
                    "temperature": 0,
                    "max_tokens": 8,
                },
            )
            swap_timings.append({
                "model": model_tag,
                "latency_ms": round(elapsed_ms, 1),
                "reply": body["choices"][0]["message"]["content"].strip()[:40],
            })
        results["multi_lora_swap"] = {
            "models_listed": [item["id"] for item in models_list.get("data", [])],
            "sequence": swap_timings,
        }
        print("  Multi-LoRA:", json.dumps(results["multi_lora_swap"]))
    finally:
        stop_process(proc)
        time.sleep(0.8)
    return results


def benchmark_large_gguf_serve(
    label: str,
    model_path: str,
    extra_args: list[str],
    port: int,
) -> dict:
    base_url = f"http://127.0.0.1:{port}"
    long_system = build_long_system_prompt()
    proc = subprocess.Popen(
        [
            str(SWAGE_EXE), "serve", model_path, "--lib", str(SWAGE_DLL),
            "--length", "2048", "--no-think", "--kv-cache-quant", "q8_0",
            "--prefix-cache-slots", "4", "--port", str(port),
            *extra_args,
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    sampler = ResourceSampler(pid=proc.pid)
    sampler.start()
    load_started = time.perf_counter()
    try:
        health = wait_server_health(proc, base_url, 240)
        load_s = round(time.perf_counter() - load_started, 2)
        t1_messages = [
            {"role": "system", "content": long_system},
            {"role": "user", "content": "Remember codeword ORION-7 and reply with exactly ACK."},
        ]
        turn1 = post_sse_ttft(
            base_url, "/v1/chat/completions",
            {"model": label, "messages": t1_messages, "temperature": 0, "max_tokens": 16},
            timeout_s=240,
        )
        t2_messages = t1_messages + [
            {"role": "assistant", "content": turn1["text"] or "ACK"},
            {"role": "user", "content": "Repeat the codeword only."},
        ]
        turn2 = post_sse_ttft(
            base_url, "/v1/chat/completions",
            {"model": label, "messages": t2_messages, "temperature": 0, "max_tokens": 16},
            timeout_s=240,
        )
        resources = sampler.stop()
        out = {
            "label": label,
            "extra_args": extra_args,
            "load_s": load_s,
            "turn1_cold": turn1,
            "turn2_warm": turn2,
            "codeword_preserved": "ORION-7" in turn2["text"].upper(),
            "peak_vram_mib": resources["peak_vram_mib"],
            "peak_ram_gb": resources["peak_ram_gb"],
            "health_kv_quant": health.get("kv_cache_quant"),
        }
        print(f"  {label}:", json.dumps(out))
        return out
    finally:
        stop_process(proc)
        time.sleep(1.5)


def main() -> None:
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        train_path, valid_path = write_tiny_sft_data(TEMP_ROOT / "data")
        suite1 = suite_1_binary_and_doctor()
        suite2, adapter_a, adapter_b = suite_2_training_and_export(train_path, valid_path)
        suite3 = suite_3_qwen4b_serving(adapter_a, adapter_b)

        print("\n=== Suite 4: Qwen3.5-35B-A3B-Q4_K_M.gguf (20.5 GiB MoE on 12 GB VRAM) ===")
        moe_lru = benchmark_large_gguf_serve(
            "qwen35_35b_a3b_lru", MODEL_35B, ["--n-cpu-moe", "0"], port=18112
        )
        moe_hybrid = benchmark_large_gguf_serve(
            "qwen35_35b_a3b_cpu_moe_4", MODEL_35B, ["--n-cpu-moe", "4"], port=18113
        )

        print("\n=== Suite 5: Qwen3.5-27B-Q4_K_M.gguf (16.74 GB Dense on 12 GB VRAM) ===")
        dense_27b = benchmark_large_gguf_serve(
            "qwen35_27b_host_layers", MODEL_27B, ["--host-layers", "32"], port=18114
        )

        payload = {
            "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hardware": {
                "gpu": "NVIDIA GeForce RTX 3060 12 GB (sm_86)",
                "cpu": "Intel Core i7-14700KF",
                "ram_gb": 64,
                "os": "Windows 11",
            },
            "commit": subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
            ).strip(),
            "suite_1_binary_and_doctor": suite1,
            "suite_2_training_and_export": suite2,
            "suite_3_qwen4b_serving": suite3,
            "suite_4_qwen35_35b_a3b_moe": {"vram_lru": moe_lru, "hybrid_cpu_moe_4": moe_hybrid},
            "suite_5_qwen35_27b_dense": dense_27b,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nALL_BENCHMARKS_SAVED={OUT_JSON}")
    finally:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
