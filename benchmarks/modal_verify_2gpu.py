"""Single-shot Modal 2-GPU (L4:2) Linux CUDA verification & benchmark for swage."""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

import modal

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "benchmarks" / "modal_2gpu_2026_12.json"

ROOT = "/"
WORK_DIR = ROOT + "work"
CACHE_DIR = ROOT + "cache"
TMP_ROOT = ROOT + "tmp"
HF_CACHE = CACHE_DIR + "/hf/swage"
TMP_DATA = TMP_ROOT + "/swage-2gpu-data"
LIB_PATH = WORK_DIR + "/build/native/libswage_native.so"
BIN_PATH = WORK_DIR + "/rust/target/release/swage"
SEARCH_PATH = ":".join([
    ROOT + "root/.cargo/bin",
    ROOT + "usr/local/cuda/bin",
    ROOT + "usr/local/bin",
    ROOT + "usr/bin",
    ROOT + "bin",
])

cache_volume = modal.Volume.from_name("swage-modal-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .apt_install(
        "build-essential",
        "pkg-config",
        "curl",
        "git",
        "ca-certificates",
        "libssl-dev",
        "python3-dev",
    )
    .run_commands(
        "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
    )
    .env({
        "PATH": SEARCH_PATH,
        "CARGO_TARGET_DIR": CACHE_DIR + "/cargo-target",
        "CARGO_HOME": CACHE_DIR + "/cargo-home",
        "HF_HOME": CACHE_DIR + "/hf",
        "SWAGE_NO_AUTO_CUDA": "1",
        "CUDA_HOME": ROOT + "usr/local/cuda",
    })
)

app = modal.App("swage-verify-2gpu", image=image)


def pack_repo(repo_root: pathlib.Path) -> bytes:
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=repo_root,
    )
    entries = raw.decode("utf-8").split("\0")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for rel in entries:
            if not rel:
                continue
            full = repo_root / rel
            if not full.is_file():
                continue
            if full.stat().st_size > 50 * 1024 * 1024:
                continue
            archive.add(full, arcname=rel)
    return buffer.getvalue()


def run_cmd(
    command: list[str] | str,
    cwd: str = WORK_DIR,
    env: dict[str, str] | None = None,
    timeout: int = 900,
    shell: bool = False,
) -> tuple[int, str, str, float]:
    started = time.perf_counter()
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        command,
        cwd=cwd,
        env=merged_env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        shell=shell,
    )
    elapsed = round(time.perf_counter() - started, 3)
    return proc.returncode, proc.stdout, proc.stderr, elapsed


def parse_last_json(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                continue
    return None


def sample_vram_mib(device_index: int = 0) -> int:
    code, out, _, _ = run_cmd(
        [
            "nvidia-smi",
            "-i",
            str(device_index),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        timeout=10,
    )
    if code == 0 and out.strip():
        try:
            return int(out.strip().splitlines()[0].strip())
        except ValueError:
            return 0
    return 0


def post_sse_ttft(base_url: str, payload: dict, timeout_s: int = 240) -> dict:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_ms: float | None = None
    chunks: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if item == "[DONE]":
                break
            parsed = json.loads(item)
            if parsed.get("usage"):
                usage = parsed["usage"]
            choices = parsed.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content_piece = delta.get("content") or ""
                reasoning_piece = delta.get("reasoning_content") or ""
                if content_piece or reasoning_piece:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - started) * 1000.0
                    if content_piece:
                        chunks.append(content_piece)
                    elif reasoning_piece:
                        chunks.append(reasoning_piece)
    total_ms = (time.perf_counter() - started) * 1000.0
    comp_tokens = usage.get("completion_tokens", 0)
    decode_tps = None
    if first_ms is not None and comp_tokens > 1 and total_ms > first_ms:
        decode_ms = total_ms - first_ms
        decode_tps = round((comp_tokens - 1) / (decode_ms / 1000.0), 2)
    cached_tokens = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    return {
        "ttft_ms": round(first_ms, 1) if first_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "decode_tok_s": decode_tps,
        "text": "".join(chunks).strip()[:160],
    }


def write_sft_dataset(data_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("What is the capital of Vietnam?", "Hanoi."),
        ("Compute 12 + 30.", "42."),
        ("Name one systems language.", "Rust."),
        ("Short reply: sky color?", "Blue."),
        ("What does GPU stand for?", "Graphics Processing Unit."),
        ("Reverse abc.", "cba."),
        ("What is 6 * 7?", "42."),
        ("State water formula.", "H2O."),
        ("What is 15 - 8?", "7."),
        ("Name the largest planet.", "Jupiter."),
        ("What is the boiling point of water in C?", "100."),
        ("Opposite of cold?", "Hot."),
        ("Binary of decimal 5?", "101."),
        ("What is 9 * 9?", "81."),
        ("Primary color mixed from blue and yellow?", "Green."),
        ("Chemical symbol for gold?", "Au."),
    ]
    train_rows = []
    for repeat in range(2):
        for prompt, answer in pairs:
            suffix = "" if repeat == 0 else " Answer briefly."
            train_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": prompt + suffix},
                        {"role": "assistant", "content": answer},
                    ]
                }
            )
    valid_rows = [
        {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
        for prompt, answer in pairs[:4]
    ]
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    train_path.write_text("\n".join(json.dumps(row) for row in train_rows) + "\n", encoding="utf-8")
    valid_path.write_text("\n".join(json.dumps(row) for row in valid_rows) + "\n", encoding="utf-8")
    return train_path, valid_path


def find_downloaded_gguf(download_report: dict | None, cache_dir: str) -> str | None:
    if download_report:
        reported = download_report.get("path")
        if isinstance(reported, str) and reported.endswith(".gguf") and os.path.isfile(reported):
            return reported
        if isinstance(reported, str) and os.path.isdir(reported):
            matches = sorted(pathlib.Path(reported).rglob("*.gguf"))
            if matches:
                return str(matches[0])
        for file_entry in download_report.get("files") or []:
            if isinstance(file_entry, str) and file_entry.endswith(".gguf") and os.path.isfile(file_entry):
                return file_entry
    root_path = pathlib.Path(cache_dir)
    if root_path.exists():
        matches = sorted(root_path.rglob("*Qwen3.5-27B*Q4_K_M*.gguf"))
        if matches:
            return str(matches[0])
        any_27b = sorted(root_path.rglob("*27B*.gguf"))
        if any_27b:
            return str(any_27b[0])
    return None


def execute_suite(archive_bytes: bytes, skip_serve: bool = False) -> dict:
    report: dict = {"ok": True, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pathlib.Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
    pathlib.Path(HF_CACHE).mkdir(parents=True, exist_ok=True)
    pathlib.Path(CACHE_DIR + "/cargo-target").mkdir(parents=True, exist_ok=True)
    pathlib.Path(CACHE_DIR + "/cargo-home").mkdir(parents=True, exist_ok=True)

    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        archive.extractall(WORK_DIR, filter="data")
        names = archive.getnames()
    now = time.time()
    for name in names:
        full_path = os.path.join(WORK_DIR, name)
        if os.path.isfile(full_path):
            os.utime(full_path, (now, now))

    # Stage 1: Hardware & Build
    stage1: dict = {}
    try:
        _, gpus, _, _ = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            timeout=20,
        )
        _, topo, _, _ = run_cmd(["nvidia-smi", "topo", "-m"], timeout=20)
        _, nvcc_out, _, _ = run_cmd(["nvcc", "--version"], timeout=20)
        stage1["gpus"] = [line.strip() for line in gpus.splitlines() if line.strip()]
        stage1["topo"] = topo.strip()
        stage1["nvcc"] = nvcc_out.strip()
        print("[stage1] GPUs:\n" + gpus, flush=True)
        print("[stage1] Topology:\n" + topo, flush=True)

        code, out, err, build_cuda_s = run_cmd(["bash", "native/build.sh", "--arch", "auto"], timeout=600)
        stage1["cuda_build_exit"] = code
        stage1["cuda_build_seconds"] = build_cuda_s
        if code != 0:
            raise RuntimeError(f"native/build.sh failed ({code}): {err[-1500:]}\n{out[-1500:]}")
        print(f"[stage1] CUDA built in {build_cuda_s}s", flush=True)

        expected_syms = [
            "swage_device_count",
            "swage_device_info",
            "swage_set_device",
            "swage_peer_copy",
            "lm_prefill_stage",
        ]
        _, nm_out, _, _ = run_cmd(["nm", "-D", LIB_PATH], timeout=30)
        stage1["exports_found"] = {
            sym: (f" {sym}" in nm_out or nm_out.endswith(sym)) for sym in expected_syms
        }

        code, out, err, build_rust_s = run_cmd(
            ["cargo", "build", "--release", "--manifest-path", "rust/Cargo.toml"],
            timeout=900,
        )
        stage1["rust_build_exit"] = code
        stage1["rust_build_seconds"] = build_rust_s
        if code != 0:
            raise RuntimeError(f"cargo build --release failed ({code}): {err[-2000:]}\n{out[-1000:]}")
        print(f"[stage1] Rust release built in {build_rust_s}s", flush=True)

        target_release_bin = pathlib.Path(CACHE_DIR) / "cargo-target" / "release" / "swage"
        local_bin = target_release_bin if target_release_bin.is_file() else pathlib.Path(BIN_PATH)
        stage1["swage_bin_path"] = str(local_bin)
        stage1["bin_mb"] = round(local_bin.stat().st_size / (1024.0 * 1024.0), 2)
        stage1["so_mb"] = round(pathlib.Path(LIB_PATH).stat().st_size / (1024.0 * 1024.0), 2)
        stage1["ok"] = True
    except Exception as exc:
        stage1["ok"] = False
        stage1["error"] = str(exc)
        report["ok"] = False
        report["stage1_build"] = stage1
        cache_volume.commit()
        return report

    report["stage1_build"] = stage1
    swage_bin = stage1["swage_bin_path"]
    runtime_env = {
        "SWAGE_NATIVE_LIB": LIB_PATH,
        "LD_LIBRARY_PATH": f"{WORK_DIR}/build/native:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "SWAGE_NO_AUTO_CUDA": "1",
    }

    # Stage 2: 2-GPU Doctor & Full Linux CUDA Test Suite
    stage2: dict = {}
    try:
        code0, out0, err0, _ = run_cmd(
            [swage_bin, "doctor", "--lib", LIB_PATH, "--json"],
            env=runtime_env,
            timeout=120,
        )
        doc0 = parse_last_json(out0)
        stage2["doctor_gpu0_exit"] = code0
        stage2["doctor_gpu0"] = doc0
        if code0 != 0 or not doc0 or not doc0.get("ok"):
            raise RuntimeError(f"doctor GPU 0 failed ({code0}): {err0[-1000:]} {out0[-1000:]}")
        if len(doc0.get("devices") or []) < 2:
            raise RuntimeError(f"Expected >=2 devices, got: {doc0.get('devices')}")

        code1, out1, err1, _ = run_cmd(
            [swage_bin, "doctor", "--device", "1", "--lib", LIB_PATH, "--json"],
            env=runtime_env,
            timeout=120,
        )
        doc1 = parse_last_json(out1)
        stage2["doctor_gpu1_exit"] = code1
        stage2["doctor_gpu1"] = doc1
        if code1 != 0 or not doc1 or not doc1.get("ok"):
            raise RuntimeError(f"doctor GPU 1 failed ({code1}): {err1[-1000:]} {out1[-1000:]}")
        print(f"[stage2] doctor 2-GPU devices: {json.dumps(doc0.get('devices'))}", flush=True)

        p10_code, p10_out, p10_err, p10_s = run_cmd(
            [
                "cargo",
                "test",
                "--manifest-path",
                "rust/Cargo.toml",
                "--",
                "--nocapture",
                "--test-threads=1",
                "phase10_",
            ],
            env=runtime_env,
            timeout=600,
        )
        p10_combined = p10_out + "\n" + p10_err
        stage2["phase10_exit"] = p10_code
        stage2["phase10_seconds"] = p10_s
        stage2["phase10_ran_real_2gpu"] = "[pass] 2-GPU peer_copy + stage-split parity" in p10_combined
        stage2["phase10_tail"] = p10_combined[-2500:]
        print(f"[stage2] phase10 tests exit={p10_code} real_2gpu={stage2['phase10_ran_real_2gpu']}", flush=True)

        full_code, full_out, full_err, full_s = run_cmd(
            [
                "cargo",
                "test",
                "--manifest-path",
                "rust/Cargo.toml",
                "--",
                "--test-threads=1",
            ],
            env=runtime_env,
            timeout=1200,
        )
        full_combined = full_out + "\n" + full_err
        summary_lines = [line for line in full_combined.splitlines() if "test result:" in line]
        failed_lines = [line for line in full_combined.splitlines() if "... FAILED" in line]
        stage2["full_test_exit"] = full_code
        stage2["full_test_seconds"] = full_s
        stage2["full_test_summary"] = summary_lines
        stage2["full_test_failed"] = failed_lines
        if full_code != 0:
            stage2["full_test_tail"] = full_combined[-4000:]
        print(f"[stage2] full tests exit={full_code} ({full_s}s): {summary_lines}", flush=True)
        stage2["ok"] = (
            p10_code == 0 and stage2["phase10_ran_real_2gpu"] and full_code == 0
        )
        if not stage2["ok"]:
            report["ok"] = False
    except Exception as exc:
        stage2["ok"] = False
        stage2["error"] = str(exc)
        report["ok"] = False
    report["stage2_tests"] = stage2

    # Stage 3: Layer-Split Plan & Real 2-GPU Training (1-GPU vs exact-ddp vs diloco)
    stage3: dict = {}
    try:
        plan_code, plan_out, plan_err, _ = run_cmd(
            [
                swage_bin,
                "plan",
                "Qwen/Qwen3.5-27B",
                "--devices",
                "0,1",
                "--lib",
                LIB_PATH,
                "--length",
                "4096",
                "--rank",
                "8",
                "--targets",
                "all",
                "--fit",
                "--json",
            ],
            env=runtime_env,
            timeout=120,
        )
        stage3["plan_27b_exit"] = plan_code
        stage3["plan_27b_stderr"] = plan_err.strip()[-1500:]
        stage3["plan_27b_json"] = parse_last_json(plan_out)
        print(f"[stage3] plan 27B 2-GPU exit={plan_code}: {plan_err.strip()[-400:]}", flush=True)

        dl_code, dl_out, dl_err, dl_s = run_cmd(
            [swage_bin, "download", "Qwen/Qwen3.5-0.8B", "--cache-dir", HF_CACHE],
            env=runtime_env,
            timeout=600,
        )
        dl_json = parse_last_json(dl_out)
        stage3["download_08b_exit"] = dl_code
        stage3["download_08b_seconds"] = dl_s
        if dl_code != 0 or not dl_json or not dl_json.get("path"):
            raise RuntimeError(f"download Qwen3.5-0.8B failed ({dl_code}): {dl_err[-1000:]} {dl_out[-1000:]}")
        model_08b_path = dl_json["path"]
        stage3["model_08b_path"] = model_08b_path

        train_path, valid_path = write_sft_dataset(pathlib.Path(TMP_DATA))
        runs = [
            ("1gpu_baseline", TMP_ROOT + "/out_1gpu", ["--device", "0"]),
            (
                "2gpu_exact_ddp",
                TMP_ROOT + "/out_2gpu_ddp",
                ["--devices", "0,1", "--sync-mode", "exact-ddp"],
            ),
            (
                "2gpu_diloco",
                TMP_ROOT + "/out_2gpu_diloco",
                ["--devices", "0,1", "--sync-mode", "diloco", "--diloco-sync-every", "4"],
            ),
        ]
        train_results: dict = {}
        all_train_ok = True
        for label, out_dir, extra_flags in runs:
            run_cmd(["rm", "-rf", out_dir, out_dir + "_w1"], timeout=30)
            command = [
                swage_bin,
                "train",
                model_08b_path,
                str(train_path),
                str(valid_path),
                out_dir,
                "--lib",
                LIB_PATH,
                "--length",
                "256",
                "--rank",
                "8",
                "--targets",
                "q_proj,v_proj",
                "--epochs",
                "2",
                "--optim",
                "adamw8bit",
                "--cache-dir",
                HF_CACHE,
            ] + extra_flags
            t_code, t_out, t_err, t_s = run_cmd(command, env=runtime_env, timeout=600)
            out_path = pathlib.Path(out_dir)
            adapter_file = out_path / "best" / "adapter_model.safetensors"
            summary_file = out_path / "summary.json"
            summary_data = None
            if summary_file.is_file():
                summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
            entry = {
                "exit": t_code,
                "wall_seconds": t_s,
                "adapter_exists": adapter_file.is_file(),
                "summary_exists": summary_file.is_file(),
                "worker1_isolated_exists": (out_path / "worker_1").is_dir(),
                "summary": summary_data,
            }
            if t_code != 0 or not adapter_file.is_file() or not summary_file.is_file():
                all_train_ok = False
                entry["stderr_tail"] = t_err[-2000:]
                entry["stdout_tail"] = t_out[-1000:]
            train_results[label] = entry
            print(
                f"[stage3] {label}: exit={t_code} wall={t_s}s adapter={adapter_file.is_file()}",
                flush=True,
            )

        base_s = train_results.get("1gpu_baseline", {}).get("wall_seconds", 0.0)
        ddp_s = train_results.get("2gpu_exact_ddp", {}).get("wall_seconds", 0.0)
        diloco_s = train_results.get("2gpu_diloco", {}).get("wall_seconds", 0.0)
        stage3["speedup_ddp_vs_1gpu"] = round(base_s / ddp_s, 3) if ddp_s > 0 else None
        stage3["speedup_diloco_vs_1gpu"] = round(base_s / diloco_s, 3) if diloco_s > 0 else None
        stage3["runs"] = train_results
        stage3["ok"] = all_train_ok
        if not all_train_ok:
            report["ok"] = False
    except Exception as exc:
        stage3["ok"] = False
        stage3["error"] = str(exc)
        report["ok"] = False
    report["stage3_training"] = stage3

    # Stage 4: 24 GB Full-VRAM Resident Qwen3.5-27B Q4_K_M Serving Benchmark
    stage4: dict = {"skipped": skip_serve}
    if not skip_serve:
        server_proc = None
        try:
            dl_code, dl_out, dl_err, dl_s = run_cmd(
                [swage_bin, "download", "unsloth/Qwen3.5-27B-GGUF:Q4_K_M", "--cache-dir", HF_CACHE],
                env=runtime_env,
                timeout=900,
            )
            dl_json = parse_last_json(dl_out)
            stage4["download_27b_exit"] = dl_code
            stage4["download_27b_seconds"] = dl_s
            gguf_path = find_downloaded_gguf(dl_json, HF_CACHE)
            if dl_code != 0 or not gguf_path:
                raise RuntimeError(
                    f"download Qwen3.5-27B-GGUF:Q4_K_M failed ({dl_code}): {dl_err[-1000:]} {dl_out[-1000:]}"
                )
            stage4["gguf_path"] = gguf_path
            stage4["gguf_gb"] = round(pathlib.Path(gguf_path).stat().st_size / (1024.0**3), 2)
            print(f"[stage4] 27B GGUF ready ({stage4['gguf_gb']} GB): {gguf_path}", flush=True)

            port = 18099
            base_url = f"http://127.0.0.1:{port}"
            server_env = os.environ.copy()
            server_env.update(runtime_env)
            server_proc = subprocess.Popen(
                [
                    swage_bin,
                    "serve",
                    gguf_path,
                    "--lib",
                    LIB_PATH,
                    "--port",
                    str(port),
                    "--length",
                    "4096",
                    "--prefix-cache-ram-mb",
                    "4096",
                ],
                cwd=WORK_DIR,
                env=server_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )

            peak_vram = [sample_vram_mib(0)]
            stop_sampler = threading.Event()

            def _sample() -> None:
                while not stop_sampler.is_set():
                    current = sample_vram_mib(0)
                    if current > peak_vram[0]:
                        peak_vram[0] = current
                    time.sleep(0.5)

            sampler_thread = threading.Thread(target=_sample, daemon=True)
            sampler_thread.start()

            ready = False
            deadline = time.time() + 240
            while time.time() < deadline:
                if server_proc.poll() is not None:
                    err_text = server_proc.stderr.read() if server_proc.stderr else ""
                    raise RuntimeError(f"swage serve exited ({server_proc.returncode}): {err_text[-2000:]}")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
                        health = json.loads(response.read().decode("utf-8"))
                        if health.get("status") == "ok" or health.get("ok"):
                            ready = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("swage serve timed out waiting for /health")

            long_context = " ".join(
                [
                    f"Module {index}: deterministic KV prefix caching avoids recomputing unchanged tokens across multi-turn chats."
                    for index in range(1, 75)
                ]
            )
            system_msg = {
                "role": "system",
                "content": "You are a concise technical assistant. Reference context:\n" + long_context,
            }
            turn1 = post_sse_ttft(
                base_url,
                {
                    "model": "qwen3.5-27b",
                    "messages": [system_msg, {"role": "user", "content": "Summarize module 10 in one short sentence."}],
                    "temperature": 0.0,
                    "max_tokens": 64,
                },
            )
            turn2 = post_sse_ttft(
                base_url,
                {
                    "model": "qwen3.5-27b",
                    "messages": [
                        system_msg,
                        {"role": "user", "content": "Summarize module 10 in one short sentence."},
                        {"role": "assistant", "content": turn1["text"]},
                        {"role": "user", "content": "Now give one crisp takeaway about KV cache hits."},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 64,
                },
            )
            stop_sampler.set()
            sampler_thread.join(timeout=3)
            stage4["turn1_cold"] = turn1
            stage4["turn2_warm"] = turn2
            stage4["peak_vram_gpu0_mib"] = peak_vram[0]
            stage4["ok"] = True
            print(
                f"[stage4] 27B Cold TTFT={turn1['ttft_ms']}ms ({turn1['decode_tok_s']} tok/s), "
                f"Warm TTFT={turn2['ttft_ms']}ms (cached={turn2['cached_tokens']}, {turn2['decode_tok_s']} tok/s), "
                f"peakVRAM={peak_vram[0]} MiB",
                flush=True,
            )
        except Exception as exc:
            stage4["ok"] = False
            stage4["error"] = str(exc)
            report["ok"] = False
        finally:
            if server_proc is not None and server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server_proc.kill()
                    server_proc.wait(timeout=5)
    report["stage4_serve_27b"] = stage4

    cache_volume.commit()
    return report


@app.function(
    gpu="L4:2",
    cpu=8.0,
    memory=32768,
    timeout=2400,
    volumes={CACHE_DIR: cache_volume},
)
def run_l4_2(archive_bytes: bytes, skip_serve: bool = False) -> dict:
    return execute_suite(archive_bytes, skip_serve=skip_serve)


@app.function(
    gpu="A10G:2",
    cpu=8.0,
    memory=32768,
    timeout=2400,
    volumes={CACHE_DIR: cache_volume},
)
def run_a10g_2(archive_bytes: bytes, skip_serve: bool = False) -> dict:
    return execute_suite(archive_bytes, skip_serve=skip_serve)


@app.function(
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=900,
    volumes={CACHE_DIR: cache_volume},
)
def run_l4_1_serve_only(archive_bytes: bytes) -> dict:
    """Reuses cached swage binary and 27B GGUF on /cache to benchmark Stage 4 on 1x L4."""
    pathlib.Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        archive.extractall(WORK_DIR, filter="data")

    cached_so = pathlib.Path(CACHE_DIR) / "libswage_native.so"
    target_so = pathlib.Path(LIB_PATH)
    target_so.parent.mkdir(parents=True, exist_ok=True)
    if cached_so.is_file():
        import shutil
        shutil.copy2(cached_so, target_so)
    elif not target_so.is_file():
        code, out, err, _ = run_cmd(["bash", "native/build.sh", "--arch", "sm_89"], timeout=600)
        if code != 0:
            return {"ok": False, "error": f"native/build.sh failed ({code}): {err[-1000:]}\n{out[-1000:]}"}
        import shutil
        shutil.copy2(target_so, cached_so)

    swage_bin = str(pathlib.Path(CACHE_DIR) / "cargo-target" / "release" / "swage")
    runtime_env = {
        "SWAGE_NATIVE_LIB": LIB_PATH,
        "LD_LIBRARY_PATH": f"{WORK_DIR}/build/native:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "SWAGE_NO_AUTO_CUDA": "1",
    }
    gguf_path = find_downloaded_gguf(None, HF_CACHE)
    if not gguf_path:
        return {"ok": False, "error": f"Cached 27B GGUF not found under {HF_CACHE}"}

    port = 18099
    base_url = f"http://127.0.0.1:{port}"
    server_env = os.environ.copy()
    server_env.update(runtime_env)
    server_proc = subprocess.Popen(
        [
            swage_bin,
            "serve",
            gguf_path,
            "--lib",
            LIB_PATH,
            "--port",
            str(port),
            "--length",
            "4096",
            "--prefix-cache-ram-mb",
            "4096",
            "--no-think",
        ],
        cwd=WORK_DIR,
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    peak_vram = [sample_vram_mib(0)]
    stop_sampler = threading.Event()

    def _sample() -> None:
        while not stop_sampler.is_set():
            current = sample_vram_mib(0)
            if current > peak_vram[0]:
                peak_vram[0] = current
            time.sleep(0.5)

    sampler_thread = threading.Thread(target=_sample, daemon=True)
    sampler_thread.start()
    result: dict = {
        "skipped": False,
        "gguf_path": gguf_path,
        "gguf_gb": round(pathlib.Path(gguf_path).stat().st_size / (1024.0**3), 2),
        "resident_gpu": "1x NVIDIA L4 24 GB (sm_89)",
    }
    try:
        load_started = time.perf_counter()
        ready = False
        deadline = time.time() + 240
        while time.time() < deadline:
            if server_proc.poll() is not None:
                err_text = server_proc.stderr.read() if server_proc.stderr else ""
                raise RuntimeError(f"swage serve exited ({server_proc.returncode}): {err_text[-2000:]}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as response:
                    health = json.loads(response.read().decode("utf-8"))
                    if health.get("status") == "ok" or health.get("ok"):
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("swage serve timed out waiting for /health")
        result["load_seconds"] = round(time.perf_counter() - load_started, 2)

        long_context = " ".join(
            [
                f"Module {index}: deterministic KV prefix caching avoids recomputing unchanged tokens across multi-turn chats."
                for index in range(1, 75)
            ]
        )
        system_msg = {
            "role": "system",
            "content": "You are a concise technical assistant. Reference context:\n" + long_context,
        }
        turn1 = post_sse_ttft(
            base_url,
            {
                "model": "qwen3.5-27b",
                "messages": [system_msg, {"role": "user", "content": "Summarize module 10 in one short sentence."}],
                "temperature": 0.0,
                "max_tokens": 64,
            },
        )
        turn2 = post_sse_ttft(
            base_url,
            {
                "model": "qwen3.5-27b",
                "messages": [
                    system_msg,
                    {"role": "user", "content": "Summarize module 10 in one short sentence."},
                    {"role": "assistant", "content": turn1["text"]},
                    {"role": "user", "content": "Now give one crisp takeaway about KV cache hits."},
                ],
                "temperature": 0.0,
                "max_tokens": 64,
            },
        )
        result["turn1_cold"] = turn1
        result["turn2_warm"] = turn2
        result["peak_vram_gpu0_mib"] = peak_vram[0]
        result["ok"] = True
        print(
            f"[stage4] 27B Cold TTFT={turn1['ttft_ms']}ms ({turn1['decode_tok_s']} tok/s), "
            f"Warm TTFT={turn2['ttft_ms']}ms (cached={turn2['cached_tokens']}, {turn2['decode_tok_s']} tok/s), "
            f"peakVRAM={peak_vram[0]} MiB, load={result['load_seconds']}s",
            flush=True,
        )
    except Exception as exc:
        result["ok"] = False
        result["error"] = str(exc)
    finally:
        stop_sampler.set()
        sampler_thread.join(timeout=3)
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
    cache_volume.commit()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2-GPU swage verification on Modal.")
    parser.add_argument("--gpu", default="L4:2", choices=["L4:2", "A10G:2"])
    parser.add_argument("--skip-serve", action="store_true")
    parser.add_argument("--serve-only", action="store_true")
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()

    archive_bytes = pack_repo(REPO_ROOT)
    print(f"[modal] packed repo: {len(archive_bytes) / 1e6:.2f} MB, target={'L4 (serve-only)' if args.serve_only else args.gpu}", flush=True)
    if args.serve_only:
        with modal.enable_output(), app.run():
            stage4 = run_l4_1_serve_only.remote(archive_bytes)
        out_path = pathlib.Path(args.out)
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
        existing["stage4_serve_27b"] = stage4
        existing["ok"] = bool(
            existing.get("stage1_build", {}).get("ok")
            and existing.get("stage2_tests", {}).get("ok")
            and existing.get("stage3_training", {}).get("ok")
            and stage4.get("ok")
        )
        out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"[modal] updated {out_path} (stage4_ok={stage4.get('ok')}, overall_ok={existing['ok']})", flush=True)
        if not stage4.get("ok"):
            sys.exit(1)
        return

    runner = run_l4_2 if args.gpu == "L4:2" else run_a10g_2
    with modal.enable_output(), app.run():
        report = runner.remote(archive_bytes, skip_serve=args.skip_serve)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[modal] wrote report to {out_path} (ok={report.get('ok')})", flush=True)
    if not report.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
