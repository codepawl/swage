"""Stdlib-only multi-turn Python REPL environment server for `swage grpo --env-url`."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import io
import json
import math
import re
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODE_BLOCK_PATTERN = re.compile(r"```(?:repl|python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FINAL_VAR_PATTERN = re.compile(r"FINAL_VAR\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
FINAL_CALL_PATTERN = re.compile(r"FINAL\(\s*(.*?)\s*\)", re.DOTALL)
MAX_OBSERVATION_CHARS = 1500
EXEC_TIMEOUT_SECONDS = 5.0
ALLOWED_IMPORTS = {
    "re",
    "json",
    "math",
    "collections",
    "itertools",
    "functools",
    "statistics",
    "datetime",
}
REAL_IMPORT = __import__


def safe_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    root_module = name.split(".", 1)[0]
    if root_module not in ALLOWED_IMPORTS:
        raise ImportError(f"Module '{name}' is not allowed in the RLM sandbox")
    return REAL_IMPORT(name, globals_dict, locals_dict, fromlist, level)


def normalize_answer(text: str) -> str:
    return re.sub(r"[\s,$]+", "", text.strip()).rstrip(".").lower()


def answers_match(candidate: str, expected: str | None) -> bool:
    if expected is None:
        return False
    norm_cand = normalize_answer(candidate)
    norm_exp = normalize_answer(expected)
    if norm_cand == norm_exp:
        return True
    try:
        return abs(float(norm_cand) - float(norm_exp)) <= 1e-6
    except ValueError:
        return False


def post_chat_completion(
    serve_url: str,
    prompt: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout_seconds: float = 120.0,
) -> str:
    endpoint = serve_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = json.loads(response.read().decode("utf-8"))
    return str(body["choices"][0]["message"].get("content", ""))


def build_safe_builtins() -> dict[str, Any]:
    allowed_names = [
        "Exception",
        "ValueError",
        "KeyError",
        "TypeError",
        "IndexError",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "len",
        "list",
        "map",
        "max",
        "min",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    ]
    builtin_dict = __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__
    safe_map = {name: builtin_dict[name] for name in allowed_names if name in builtin_dict}
    safe_map["__import__"] = safe_import
    return safe_map


def compute_reward(passed: bool, ran_clean_repl: bool, format_bonus: float) -> float:
    if passed and ran_clean_repl:
        return 1.0
    if passed:
        return 0.8
    if ran_clean_repl and format_bonus > 0.0:
        return format_bonus
    return 0.0


class ReplSessionStore:
    def __init__(self, serve_url: str | None, serve_model: str, sub_max_tokens: int) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._clean_repl_flags: dict[str, bool] = {}
        self._serve_url = serve_url
        self._serve_model = serve_model
        self._sub_max_tokens = sub_max_tokens

    def _create_namespace(self, metadata: dict[str, Any]) -> dict[str, Any]:
        context_text = ""
        if isinstance(metadata.get("context"), str):
            context_text = metadata["context"]
        elif isinstance(metadata.get("context_file"), str):
            with open(metadata["context_file"], "r", encoding="utf-8", errors="replace") as handle:
                context_text = handle.read()

        def llm_query(sub_prompt: str) -> str:
            if not self._serve_url:
                return "[llm_query disabled: start server with --serve-url]"
            return post_chat_completion(
                self._serve_url,
                str(sub_prompt),
                self._serve_model,
                self._sub_max_tokens,
                0.0,
            )

        def llm_query_batched(sub_prompts: list[str]) -> list[str]:
            if not self._serve_url:
                return ["[llm_query_batched disabled]" for _ in sub_prompts]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(sub_prompts), 8))) as pool:
                return list(pool.map(llm_query, sub_prompts))

        return {
            "__builtins__": build_safe_builtins(),
            "context": context_text,
            "re": re,
            "json": json,
            "math": math,
            "collections": collections,
            "defaultdict": collections.defaultdict,
            "Counter": collections.Counter,
            "llm_query": llm_query,
            "llm_query_batched": llm_query_batched,
        }

    def get_or_create(self, session_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing
            created = self._create_namespace(metadata)
            self._sessions[session_id] = created
            self._clean_repl_flags[session_id] = False
            return created

    def mark_clean_repl(self, session_id: str) -> None:
        with self._lock:
            self._clean_repl_flags[session_id] = True

    def ran_clean_repl(self, session_id: str) -> bool:
        with self._lock:
            return self._clean_repl_flags.get(session_id, False)

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._clean_repl_flags.pop(session_id, None)


def execute_code_with_timeout(code: str, namespace: dict[str, Any], timeout_seconds: float) -> tuple[str, bool]:
    output_buffer = io.StringIO()
    error_holder: list[BaseException] = []

    def runner() -> None:
        try:
            with contextlib.redirect_stdout(output_buffer):
                exec(compile(code, "<repl>", "exec"), namespace, namespace)
        except BaseException as exc:  # noqa: BLE001
            error_holder.append(exc)

    worker = threading.Thread(target=runner, daemon=True)
    worker.start()
    worker.join(timeout_seconds)
    if worker.is_alive():
        return f"ERROR: execution timed out after {timeout_seconds:.1f}s", True
    if error_holder:
        return f"ERROR: {type(error_holder[0]).__name__}: {error_holder[0]}", True
    output = output_buffer.getvalue().strip()
    if len(output) > MAX_OBSERVATION_CHARS:
        output = output[:MAX_OBSERVATION_CHARS] + "\n...[truncated]"
    return output or "(ok, no stdout)", False


def extract_final_answer(completion: str, namespace: dict[str, Any]) -> tuple[str | None, str | None]:
    outside_code = CODE_BLOCK_PATTERN.sub("", completion)
    var_match = FINAL_VAR_PATTERN.search(outside_code)
    if var_match:
        name = var_match.group(1)
        if name in namespace:
            return str(namespace[name]), "var"
    call_match = FINAL_CALL_PATTERN.search(outside_code)
    if call_match:
        raw = call_match.group(1).strip()
        if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
            return raw[1:-1], "literal"
        return raw, "literal"
    return None, None


def make_handler(
    store: ReplSessionStore,
    max_turns: int,
    format_bonus: float,
) -> type[BaseHTTPRequestHandler]:
    class EnvHandler(BaseHTTPRequestHandler):
        def log_message(self, format_string: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/step":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            session_id = str(body.get("session_id", "default"))
            turn = int(body.get("turn", 0))
            completion = str(body.get("completion", ""))
            expected = body.get("answer")
            expected_str = str(expected) if expected is not None else None
            metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
            namespace = store.get_or_create(session_id, metadata)

            code_blocks = CODE_BLOCK_PATTERN.findall(completion)
            outputs: list[str] = []
            for block in code_blocks:
                text, failed = execute_code_with_timeout(block, namespace, EXEC_TIMEOUT_SECONDS)
                if not failed and text != "(ok, no stdout)":
                    store.mark_clean_repl(session_id)
                outputs.append(text)

            ran_clean = store.ran_clean_repl(session_id)
            final_candidate, final_kind = extract_final_answer(completion, namespace)
            ignore_premature_literal = (
                final_kind == "literal"
                and bool(code_blocks)
                and (turn + 1 < max_turns)
            )
            if final_candidate is not None and not ignore_premature_literal:
                passed = answers_match(final_candidate, expected_str)
                reward = compute_reward(passed, ran_clean, format_bonus)
                store.drop(session_id)
                self._send_json(
                    200,
                    {
                        "observation": "",
                        "done": True,
                        "reward": reward,
                        "passed": passed,
                    },
                )
                return

            if turn + 1 >= max_turns:
                fallback = outputs[-1] if outputs else completion.strip()
                passed = answers_match(fallback, expected_str)
                reward = compute_reward(passed, ran_clean, format_bonus)
                store.drop(session_id)
                self._send_json(
                    200,
                    {
                        "observation": "\n".join(outputs),
                        "done": True,
                        "reward": reward,
                        "passed": passed,
                    },
                )
                return

            if outputs:
                observation = "REPL output:\n" + "\n---\n".join(outputs)
                if ignore_premature_literal:
                    observation += "\nVerify the output above and reply FINAL(<answer>)."
            else:
                observation = (
                    "No ```repl code block or FINAL(...) found. "
                    "Use a ```repl block to inspect `context` and print findings, "
                    "or return FINAL(answer)."
                )
            self._send_json(
                200,
                {
                    "observation": observation,
                    "done": False,
                    "reward": None,
                    "passed": None,
                },
            )

    return EnvHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference RLM REPL environment server for swage grpo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--format-bonus", type=float, default=0.0)
    parser.add_argument("--serve-url", default=None, help="Optional swage serve base URL for llm_query()")
    parser.add_argument("--serve-model", default="default")
    parser.add_argument("--sub-max-tokens", type=int, default=256)
    args = parser.parse_args()

    store = ReplSessionStore(args.serve_url, args.serve_model, args.sub_max_tokens)
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(store, args.max_turns, args.format_bonus),
    )
    print(f"[rlm-env] listening on http://{args.host}:{args.port}/step", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
