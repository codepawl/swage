"""Build a PEP 427 wheel for swage-ai (pure or bundled with native binaries)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import pathlib
import re
import stat
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
SOURCE_DIR = PACKAGE_ROOT / "swage_ai"


def _read_version() -> str:
    init_text = (SOURCE_DIR / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', init_text, re.MULTILINE)
    if not match:
        raise RuntimeError("Could not find __version__ in swage_ai/__init__.py")
    return match.group(1)


VERSION = _read_version()
DIST_NAME = "swage_ai"


def _hash_digest(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def _build_metadata() -> str:
    readme = (PACKAGE_ROOT / "README.md").read_text(encoding="utf-8")
    return (
        "Metadata-Version: 2.1\n"
        "Name: swage-ai\n"
        f"Version: {VERSION}\n"
        "Summary: Zero-PyTorch, zero-nvcc Python wrapper and CLI for swage native CUDA training, GRPO, and serving.\n"
        "Author: CodePawl\n"
        "License: MIT\n"
        "Requires-Python: >=3.9\n"
        "Project-URL: Repository, https://github.com/codepawl/swage\n"
        "Project-URL: Releases, https://github.com/codepawl/swage/releases\n"
        "Project-URL: Issues, https://github.com/codepawl/swage/issues\n"
        "Classifier: Development Status :: 4 - Beta\n"
        "Classifier: Intended Audience :: Developers\n"
        "Classifier: Operating System :: Microsoft :: Windows\n"
        "Classifier: Operating System :: POSIX :: Linux\n"
        "Classifier: Programming Language :: Python :: 3\n"
        "Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence\n"
        "Content-Type: text/markdown\n"
        "\n"
        f"{readme}"
    )


def _build_wheel_metadata(platform_tag: str) -> str:
    is_pure = "true" if platform_tag == "any" else "false"
    return (
        "Wheel-Version: 1.0\n"
        "Generator: swage-ai-build-wheel\n"
        f"Root-Is-Purelib: {is_pure}\n"
        f"Tag: py3-none-{platform_tag}\n"
    )


def _write_entry(
    archive: zipfile.ZipFile,
    records: list[str],
    arcname: str,
    data: bytes,
    executable: bool = False,
) -> None:
    info = zipfile.ZipInfo(arcname)
    info.date_time = (2026, 12, 25, 0, 0, 0)
    info.compress_type = zipfile.ZIP_DEFLATED
    mode = 0o100755 if executable else 0o100644
    info.external_attr = (mode | stat.S_IFREG) << 16
    archive.writestr(info, data)
    records.append(f"{arcname},{_hash_digest(data)},{len(data)}")


def build_wheel(
    *,
    platform_tag: str,
    binary_path: pathlib.Path | None,
    library_path: pathlib.Path | None,
    output_dir: pathlib.Path,
) -> pathlib.Path:
    if (binary_path is None) != (library_path is None):
        raise ValueError("Pass both --bin and --lib together, or omit both for a pure wheel.")

    output_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"{DIST_NAME}-{VERSION}-py3-none-{platform_tag}.whl"
    wheel_path = output_dir / wheel_name
    dist_info = f"{DIST_NAME}-{VERSION}.dist-info"
    records: list[str] = []

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(SOURCE_DIR.rglob("*.py")):
            relative = file_path.relative_to(PACKAGE_ROOT).as_posix()
            _write_entry(archive, records, relative, file_path.read_bytes())

        if binary_path is not None and library_path is not None:
            if not binary_path.is_file():
                raise FileNotFoundError(f"Binary not found: {binary_path}")
            if not library_path.is_file():
                raise FileNotFoundError(f"Native library not found: {library_path}")
            _write_entry(
                archive,
                records,
                f"swage_ai/_bin/{binary_path.name}",
                binary_path.read_bytes(),
                executable=not binary_path.name.endswith(".exe"),
            )
            _write_entry(
                archive,
                records,
                f"swage_ai/_bin/{library_path.name}",
                library_path.read_bytes(),
                executable=library_path.name.endswith(".so"),
            )

        _write_entry(archive, records, f"{dist_info}/METADATA", _build_metadata().encode("utf-8"))
        _write_entry(archive, records, f"{dist_info}/WHEEL", _build_wheel_metadata(platform_tag).encode("utf-8"))
        entry_points = "[console_scripts]\nswage = swage_ai.cli:main\nswage-ai = swage_ai.cli:main\n"
        _write_entry(archive, records, f"{dist_info}/entry_points.txt", entry_points.encode("utf-8"))

        license_path = PACKAGE_ROOT.parent / "LICENSE"
        if license_path.is_file():
            _write_entry(archive, records, f"{dist_info}/LICENSE", license_path.read_bytes())

        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,")
        record_bytes = ("\n".join(records) + "\n").encode("utf-8")
        info = zipfile.ZipInfo(record_name)
        info.date_time = (2026, 12, 25, 0, 0, 0)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o100644 | stat.S_IFREG) << 16
        archive.writestr(info, record_bytes)

    print(f"Built {wheel_path} ({wheel_path.stat().st_size:,} bytes)")
    return wheel_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a swage-ai PEP 427 wheel.")
    parser.add_argument("--platform", default="any", help="Wheel platform tag (e.g. any, win_amd64, manylinux_2_28_x86_64)")
    parser.add_argument("--bin", type=pathlib.Path, default=None, help="Path to native swage executable")
    parser.add_argument("--lib", type=pathlib.Path, default=None, help="Path to native CUDA shared library")
    parser.add_argument("--out", type=pathlib.Path, default=PACKAGE_ROOT.parent / "dist", help="Output directory")
    arguments = parser.parse_args()
    build_wheel(
        platform_tag=arguments.platform,
        binary_path=arguments.bin,
        library_path=arguments.lib,
        output_dir=arguments.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
