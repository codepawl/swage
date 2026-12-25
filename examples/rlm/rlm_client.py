"""Stdlib-only Recursive Language Model (RLM) client targeting `swage serve`."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import re
import sys
import time
import urllib.request
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CODE_BLOCK_PATTERN = re.compile(r"```(?:repl|python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FINAL_VAR_PATTERN = re.compile(r"FINAL_VAR\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")
FINAL_CALL_PATTERN = re.compile(r"FINAL\(\s*(.*?)\s*\)", re.DOTALL)
MAX_OBS_CHARS = 2000

DEFAULT_SYSTEM_PROMPT = (
    "You are a Recursive Language Model (RLM). The user's large document is stored in a Python variable "
    "`context` inside your REPL. You can inspect, slice, search, and aggregate `context` by writing Python "
    "inside ```repl ... ``` code blocks. You also have `llm_query(prompt)` and "
    "`llm_query_batched(prompts)` to call smaller worker sub-queries in parallel. "
    "Always verify with Python output, then finish with FINAL(answer) or FINAL_VAR(var_name)."
)


def http_get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def http_post_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float = 180.0,
) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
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
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def run_rlm_loop(
    base_url: str,
    model: str,
    context_text: str,
    question: str,
    max_turns: int,
    max_tokens: int,
    sub_max_tokens: int,
    temperature: float,
    scripted_turn_one: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    subcall_stats: list[dict[str, Any]] = []

    def llm_query(sub_prompt: str) -> str:
        body = http_post_chat(
            base_url,
            model,
            [{"role": "user", "content": str(sub_prompt)}],
            sub_max_tokens,
            0.0,
        )
        usage = body.get("usage", {})
        subcall_stats.append(usage)
        return str(body["choices"][0]["message"].get("content", ""))

    def llm_query_batched(sub_prompts: list[str]) -> list[str]:
        if not sub_prompts:
            return []
        workers = max(1, min(len(sub_prompts), 8))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(llm_query, sub_prompts))

    namespace: dict[str, Any] = {
        "context": context_text,
        "re": re,
        "json": json,
        "math": math,
        "llm_query": llm_query,
        "llm_query_batched": llm_query_batched,
    }
    messages: list[dict[str, str]] = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context length: {len(context_text)} characters.\n"
                f"Question: {question}"
            ),
        },
    ]

    turn_stats: list[dict[str, Any]] = []
    final_answer: str | None = None

    for turn in range(max_turns):
        if turn == 0 and scripted_turn_one is not None:
            reply_text = scripted_turn_one
            usage = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        else:
            body = http_post_chat(base_url, model, messages, max_tokens, temperature)
            reply_text = str(body["choices"][0]["message"].get("content", ""))
            usage = body.get("usage", {})
        turn_stats.append({"turn": turn, **usage})
        cached_count = (
            usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            or usage.get("cached_tokens", 0)
        )
        print(
            f"[rlm] turn={turn} prompt={usage.get('prompt_tokens', 0)} "
            f"cached={cached_count} completion={usage.get('completion_tokens', 0)}",
            flush=True,
        )
        messages.append({"role": "assistant", "content": reply_text})

        code_blocks = CODE_BLOCK_PATTERN.findall(reply_text)
        outputs: list[str] = []
        for block in code_blocks:
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer):
                    exec(compile(block, "<repl>", "exec"), namespace, namespace)
                out_text = buffer.getvalue().strip() or "(ok)"
            except Exception as exc:  # noqa: BLE001
                out_text = f"ERROR: {type(exc).__name__}: {exc}"
            if len(out_text) > MAX_OBS_CHARS:
                out_text = out_text[:MAX_OBS_CHARS] + "\n...[truncated]"
            outputs.append(out_text)

        var_match = FINAL_VAR_PATTERN.search(reply_text)
        if var_match and var_match.group(1) in namespace:
            final_answer = str(namespace[var_match.group(1)])
            break
        call_match = FINAL_CALL_PATTERN.search(reply_text)
        if call_match:
            raw = call_match.group(1).strip()
            if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
                final_answer = raw[1:-1]
            else:
                final_answer = raw
            break

        if outputs:
            messages.append({"role": "user", "content": "REPL output:\n" + "\n---\n".join(outputs)})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": "Respond with a ```repl block or FINAL(answer).",
                }
            )

    health = http_get_json(base_url.rstrip("/") + "/health")
    elapsed = time.perf_counter() - started
    return {
        "final_answer": final_answer,
        "turns": turn_stats,
        "subcalls": len(subcall_stats),
        "elapsed_seconds": round(elapsed, 3),
        "health": health,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference RLM client for swage serve")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="default")
    parser.add_argument("--context-file", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--sub-max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    with open(args.context_file, "r", encoding="utf-8", errors="replace") as handle:
        context_text = handle.read()
    result = run_rlm_loop(
        args.base_url,
        args.model,
        context_text,
        args.question,
        args.max_turns,
        args.max_tokens,
        args.sub_max_tokens,
        args.temperature,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
