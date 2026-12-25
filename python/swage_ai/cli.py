"""CLI shim that forwards arguments directly to the native swage binary."""

from __future__ import annotations

import os
import subprocess
import sys

from .binary import resolve_binary, resolve_native_lib


def _has_flag(arguments: list[str], flag: str) -> bool:
    for item in arguments:
        if item == flag or item.startswith(f"{flag}="):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        binary = resolve_binary(auto_download=True)
    except Exception as error:
        sys.stderr.write(f"[swage-ai] {error}\n")
        return 1

    command = [str(binary), *args]
    if args and not args[0].startswith("-") and not _has_flag(args, "--lib"):
        native_lib = resolve_native_lib(binary)
        sibling_exists = native_lib is not None and native_lib.parent == binary.parent
        if native_lib is not None and not sibling_exists:
            command.extend(["--lib", str(native_lib)])

    try:
        if os.name == "nt":
            completed = subprocess.run(command, check=False)
            return completed.returncode
        os.execv(command[0], command)
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
