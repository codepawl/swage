"""High-level Python helpers for running the native swage CLI and HTTP server."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from .binary import resolve_binary, resolve_native_lib


class SwageError(RuntimeError):
    """Raised when a native swage command exits with a non-zero status."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int = 1,
        command: Sequence[str] = (),
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.command = list(command)
        self.stderr = stderr


def _append_lib_arg(args: list[str], binary: pathlib.Path, lib: str | os.PathLike[str] | None) -> None:
    if lib is not None:
        args.extend(["--lib", os.fspath(lib)])
        return
    native_lib = resolve_native_lib(binary)
    if native_lib is not None and native_lib.parent != binary.parent:
        args.extend(["--lib", str(native_lib)])


def _parse_json_output(stdout: str, command: Sequence[str]) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise SwageError("Expected JSON output from swage but stdout was empty.", command=command)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            candidate = line.strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
        raise SwageError(
            f"Could not parse JSON output from swage:\n{text[:1000]}",
            command=command,
        )


def run(
    args: Sequence[str],
    *,
    capture: bool = False,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    auto_download: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run the native swage CLI with the given arguments."""
    binary = resolve_binary(auto_download=auto_download)
    command = [str(binary), *args]
    merged_env = None
    if env is not None:
        merged_env = os.environ.copy()
        merged_env.update(env)
    completed = subprocess.run(
        command,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=merged_env,
        check=False,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise SwageError(
            f"swage exited with status {completed.returncode}{suffix}",
            returncode=completed.returncode,
            command=command,
            stderr=completed.stderr or "",
        )
    return completed


def doctor(*, lib: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Run one NF4 check on CUDA and return the JSON health report."""
    binary = resolve_binary(auto_download=True)
    args = ["doctor", "--json"]
    _append_lib_arg(args, binary, lib)
    completed = run(args, capture=True, check=False)
    if completed.stdout.strip():
        report = _parse_json_output(completed.stdout, [str(binary), *args])
        if completed.returncode != 0:
            raise SwageError(
                report.get("error") or f"swage doctor failed with status {completed.returncode}",
                returncode=completed.returncode,
                command=[str(binary), *args],
                stderr=completed.stderr or "",
            )
        return report
    raise SwageError(
        f"swage doctor failed with status {completed.returncode}: {(completed.stderr or '').strip()}",
        returncode=completed.returncode,
        command=[str(binary), *args],
        stderr=completed.stderr or "",
    )


def plan(
    model: str | os.PathLike[str],
    *,
    length: int = 4096,
    rank: int = 4,
    targets: str = "all",
    fit: bool = True,
    batch: int = 1,
    vram_gb: float | None = None,
    ram_gb: float | None = None,
    dpo: bool = False,
    lib: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return the VRAM and RAM memory plan for a local model or HuggingFace repo ID."""
    binary = resolve_binary(auto_download=True)
    args = [
        "plan",
        os.fspath(model),
        "--length",
        str(length),
        "--rank",
        str(rank),
        "--targets",
        targets,
        "--batch",
        str(batch),
        "--json",
    ]
    if fit:
        args.append("--fit")
    if vram_gb is not None:
        args.extend(["--vram-gb", str(vram_gb)])
    if ram_gb is not None:
        args.extend(["--ram-gb", str(ram_gb)])
    if dpo:
        args.append("--dpo")
    _append_lib_arg(args, binary, lib)
    completed = run(args, capture=True, check=False)
    if completed.stdout.strip():
        report = _parse_json_output(completed.stdout, [str(binary), *args])
        if completed.returncode != 0:
            raise SwageError(
                report.get("error") or f"swage plan failed with status {completed.returncode}",
                returncode=completed.returncode,
                command=[str(binary), *args],
                stderr=completed.stderr or "",
            )
        return report
    raise SwageError(
        f"swage plan failed with status {completed.returncode}: {(completed.stderr or '').strip()}",
        returncode=completed.returncode,
        command=[str(binary), *args],
        stderr=completed.stderr or "",
    )


def download(
    model: str,
    *,
    revision: str = "main",
    cache_dir: str | os.PathLike[str] | None = None,
    output: str | os.PathLike[str] | None = None,
    lib: str | os.PathLike[str] | None = None,
) -> str:
    """Download and cache a HuggingFace safetensors or GGUF (org/repo:quant) model."""
    binary = resolve_binary(auto_download=True)
    args = ["download", model, "--revision", revision]
    if cache_dir is not None:
        args.extend(["--cache-dir", os.fspath(cache_dir)])
    if output is not None:
        args.extend(["--output", os.fspath(output)])
    _append_lib_arg(args, binary, lib)
    completed = run(args, capture=True)
    return completed.stdout.strip()


def generate(
    model: str | os.PathLike[str],
    prompt: str,
    *,
    adapter: str | os.PathLike[str] | None = None,
    max_new_tokens: int = 128,
    length: int | None = None,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.95,
    chat: bool = True,
    no_think: bool = True,
    system: str | None = None,
    fit: bool = True,
    nf4: bool = True,
    quantize_lm_head: bool = False,
    speculative: str | None = None,
    draft_model: str | os.PathLike[str] | None = None,
    draft_adapter: str | os.PathLike[str] | None = None,
    draft_tokens: int | None = None,
    json_object: bool = False,
    json_schema: str | os.PathLike[str] | None = None,
    extra_args: Sequence[str] | None = None,
    lib: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Generate text from a model and return parsed output text and timing metrics."""
    binary = resolve_binary(auto_download=True)
    args = [
        "generate",
        os.fspath(model),
        prompt,
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        str(temperature),
        "--top-k",
        str(top_k),
        "--top-p",
        str(top_p),
        "--json",
    ]
    if adapter is not None:
        args.extend(["--adapter", os.fspath(adapter)])
    if length is not None:
        args.extend(["--length", str(length)])
    if chat:
        args.append("--chat")
    if no_think:
        args.append("--no-think")
    if system is not None:
        args.extend(["--system", system])
    if fit:
        args.append("--fit")
    if nf4:
        args.append("--nf4")
    if quantize_lm_head:
        args.append("--quantize-lm-head")
    if speculative is not None:
        args.extend(["--speculative", speculative])
    if draft_model is not None:
        args.extend(["--draft-model", os.fspath(draft_model)])
    if draft_adapter is not None:
        args.extend(["--draft-adapter", os.fspath(draft_adapter)])
    if draft_tokens is not None:
        args.extend(["--draft-tokens", str(draft_tokens)])
    if json_object:
        args.append("--json-object")
    if json_schema is not None:
        args.extend(["--json-schema", os.fspath(json_schema)])
    if extra_args:
        args.extend(extra_args)
    _append_lib_arg(args, binary, lib)
    completed = run(args, capture=True)
    return _parse_json_output(completed.stdout, [str(binary), *args])


def train(
    model: str | os.PathLike[str],
    train_path: str | os.PathLike[str],
    valid_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    rank: int = 4,
    alpha: int | None = None,
    targets: str = "all",
    length: int = 2048,
    lr: float = 1e-4,
    epochs: int | None = None,
    stop_after: int | None = None,
    fit: bool = True,
    pack: bool = False,
    target_tokens_per_step: int | None = None,
    dpo: bool = False,
    no_think: bool = False,
    no_tune: bool = False,
    extra_args: Sequence[str] | None = None,
    lib: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run native QLoRA SFT or DPO training."""
    binary = resolve_binary(auto_download=True)
    args = [
        "train",
        os.fspath(model),
        os.fspath(train_path),
        os.fspath(valid_path),
        os.fspath(output_dir),
        "--rank",
        str(rank),
        "--targets",
        targets,
        "--length",
        str(length),
        "--lr",
        str(lr),
    ]
    if alpha is not None:
        args.extend(["--alpha", str(alpha)])
    if epochs is not None:
        args.extend(["--epochs", str(epochs)])
    if stop_after is not None:
        args.extend(["--stop-after", str(stop_after)])
    if fit:
        args.append("--fit")
    if pack:
        args.append("--pack")
    if target_tokens_per_step is not None:
        args.extend(["--target-tokens-per-step", str(target_tokens_per_step)])
    if dpo:
        args.append("--dpo")
    if no_think:
        args.append("--no-think")
    if no_tune:
        args.append("--no-tune")
    if extra_args:
        args.extend(extra_args)
    _append_lib_arg(args, binary, lib)
    return run(args, capture=False)


def grpo(
    model: str | os.PathLike[str],
    train_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    valid_path: str | os.PathLike[str] | None = None,
    verifier: str = "math",
    steps: int = 16,
    group_size: int = 4,
    prompts_per_step: int | None = None,
    rank: int = 8,
    targets: str = "all",
    lr: float = 5e-5,
    fit: bool = True,
    chat: bool = True,
    no_think: bool = True,
    draft_model: str | os.PathLike[str] | None = None,
    draft_tokens: int | None = None,
    env_url: str | None = None,
    extra_args: Sequence[str] | None = None,
    lib: str | os.PathLike[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run native on-policy GRPO RL with verifiable rewards."""
    binary = resolve_binary(auto_download=True)
    args = [
        "grpo",
        os.fspath(model),
        os.fspath(train_path),
        os.fspath(output_dir),
        "--verifier",
        verifier,
        "--steps",
        str(steps),
        "--group-size",
        str(group_size),
        "--rank",
        str(rank),
        "--targets",
        targets,
        "--lr",
        str(lr),
    ]
    if valid_path is not None:
        args.extend(["--valid", os.fspath(valid_path)])
    if prompts_per_step is not None:
        args.extend(["--prompts-per-step", str(prompts_per_step)])
    if fit:
        args.append("--fit")
    if chat:
        args.append("--chat")
    if no_think:
        args.append("--no-think")
    if draft_model is not None:
        args.extend(["--draft-model", os.fspath(draft_model)])
    if draft_tokens is not None:
        args.extend(["--draft-tokens", str(draft_tokens)])
    if env_url is not None:
        args.extend(["--env-url", env_url])
    if extra_args:
        args.extend(extra_args)
    _append_lib_arg(args, binary, lib)
    return run(args, capture=False)


def pack(
    model: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    max_shard_gb: float | None = None,
    extra_args: Sequence[str] | None = None,
    lib: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Pre-pack a safetensors or GGUF model into NF4-64 safetensors."""
    binary = resolve_binary(auto_download=True)
    args = ["pack", os.fspath(model), os.fspath(output_dir), "--json"]
    if max_shard_gb is not None:
        args.extend(["--max-shard-gb", str(max_shard_gb)])
    if extra_args:
        args.extend(extra_args)
    _append_lib_arg(args, binary, lib)
    completed = run(args, capture=True)
    return _parse_json_output(completed.stdout, [str(binary), *args])


class Server:
    """Context manager for an OpenAI-compatible `swage serve` subprocess."""

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        adapter: str | os.PathLike[str] | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        length: int | None = None,
        max_new_tokens: int | None = None,
        speculative: str | None = None,
        draft_model: str | os.PathLike[str] | None = None,
        draft_tokens: int | None = None,
        no_think: bool = False,
        no_ui: bool = False,
        prefix_cache_slots: int | None = None,
        max_batch_size: int | None = None,
        startup_timeout: float = 120.0,
        extra_args: Sequence[str] | None = None,
        lib: str | os.PathLike[str] | None = None,
    ) -> None:
        self.model = os.fspath(model)
        self.host = host
        self.port = port
        self.adapter = os.fspath(adapter) if adapter is not None else None
        self.api_key = api_key
        self.model_name = model_name
        self.length = length
        self.max_new_tokens = max_new_tokens
        self.speculative = speculative
        self.draft_model = os.fspath(draft_model) if draft_model is not None else None
        self.draft_tokens = draft_tokens
        self.no_think = no_think
        self.no_ui = no_ui
        self.prefix_cache_slots = prefix_cache_slots
        self.max_batch_size = max_batch_size
        self.startup_timeout = startup_timeout
        self.extra_args = list(extra_args) if extra_args else []
        self.lib = lib
        self._process: subprocess.Popen[str] | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def base_url(self) -> str:
        return f"{self.url}/v1"

    def build_command(self, binary: pathlib.Path) -> list[str]:
        args = ["serve", self.model, "--host", self.host, "--port", str(self.port)]
        if self.adapter is not None:
            args.extend(["--adapter", self.adapter])
        if self.api_key is not None:
            args.extend(["--api-key", self.api_key])
        if self.model_name is not None:
            args.extend(["--model-name", self.model_name])
        if self.length is not None:
            args.extend(["--length", str(self.length)])
        if self.max_new_tokens is not None:
            args.extend(["--max-new-tokens", str(self.max_new_tokens)])
        if self.speculative is not None:
            args.extend(["--speculative", self.speculative])
        if self.draft_model is not None:
            args.extend(["--draft-model", self.draft_model])
        if self.draft_tokens is not None:
            args.extend(["--draft-tokens", str(self.draft_tokens)])
        if self.no_think:
            args.append("--no-think")
        if self.no_ui:
            args.append("--no-ui")
        if self.prefix_cache_slots is not None:
            args.extend(["--prefix-cache-slots", str(self.prefix_cache_slots)])
        if self.max_batch_size is not None:
            args.extend(["--max-batch-size", str(self.max_batch_size)])
        args.extend(self.extra_args)
        _append_lib_arg(args, binary, self.lib)
        return [str(binary), *args]

    def health(self, timeout: float = 2.0) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.url}/health", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def start(self) -> "Server":
        if self._process is not None and self._process.poll() is None:
            return self
        binary = resolve_binary(auto_download=True)
        command = self.build_command(binary)
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            exit_code = self._process.poll()
            if exit_code is not None:
                stderr_text = ""
                if self._process.stderr is not None:
                    stderr_text = self._process.stderr.read().strip()
                self._process = None
                raise SwageError(
                    f"swage serve exited early with status {exit_code}: {stderr_text}",
                    returncode=exit_code,
                    command=command,
                    stderr=stderr_text,
                )
            try:
                self.health(timeout=1.0)
                return self
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
                time.sleep(0.25)
        self.stop()
        raise SwageError(
            f"Timed out after {self.startup_timeout}s waiting for {self.url}/health",
            command=command,
        )

    def stop(self) -> None:
        process = self._process
        if process is None:
            return
        self._process = None
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5.0)
        if process.stderr is not None:
            process.stderr.close()

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()
