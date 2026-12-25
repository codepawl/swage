"""Locate, verify, and optionally download the native swage binary."""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile

from . import __version__ as DEFAULT_VERSION
RELEASE_BASE_ENV = "SWAGE_RELEASE_BASE"
BINARY_ENV = "SWAGE_BIN"
INSTALL_DIR_ENV = "SWAGE_INSTALL_DIR"


def _executable_name() -> str:
    return "swage.exe" if os.name == "nt" else "swage"


def _native_lib_name() -> str:
    return "swage_native.dll" if os.name == "nt" else "libswage_native.so"


def _platform_asset() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows" and machine in ("amd64", "x86_64"):
        return "swage-windows-x64.zip"
    if system == "linux" and machine in ("x86_64", "amd64"):
        return "swage-linux-x64.tar.gz"
    raise RuntimeError(
        f"Unsupported platform for prebuilt swage binaries: {platform.system()} {platform.machine()}. "
        "Prebuilt binaries support Windows x64 and Linux x86_64."
    )


def _cache_root() -> pathlib.Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return pathlib.Path(local_app_data) / "swage" / "cache" / "bin"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return pathlib.Path(xdg_cache) / "swage" / "bin"
    return pathlib.Path.home() / ".cache" / "swage" / "bin"


def _release_base(version: str | None) -> str:
    override = os.environ.get(RELEASE_BASE_ENV, "").strip()
    if override:
        return override.rstrip("/")
    selected = (version or DEFAULT_VERSION).strip()
    if selected == "latest":
        return "https://github.com/codepawl/swage/releases/latest/download"
    tag = selected if selected.startswith("v") else f"v{selected}"
    return f"https://github.com/codepawl/swage/releases/download/{tag}"


def _is_python_wrapper_script(candidate: pathlib.Path) -> bool:
    """Detect pip/uv console-script shims so CLI forwarding never recurses."""
    if not candidate.is_file():
        return False
    suffix = candidate.suffix.lower()
    if os.name != "nt" and suffix == "":
        try:
            header = candidate.read_bytes()[:128]
            return header.startswith(b"#!") and b"python" in header.lower()
        except OSError:
            return False
    if os.name == "nt":
        # On Windows, pip/uv create small PE launchers (< 256 KB) containing
        # a zipped Python entry point importing swage_ai.
        try:
            size = candidate.stat().st_size
            if size < 512_000:
                payload = candidate.read_bytes()
                if b"swage_ai" in payload or b"swage.__main__" in payload or b"__main__.py" in payload:
                    return True
        except OSError:
            return False
    return False


def _has_sibling_native_lib(binary_path: pathlib.Path) -> bool:
    return (binary_path.parent / _native_lib_name()).is_file()


def _checkout_candidates() -> list[tuple[pathlib.Path, pathlib.Path]]:
    # python/swage_ai/binary.py -> parents[2] is repo root when running from a checkout.
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    binary_name = _executable_name()
    library_name = _native_lib_name()
    return [
        (
            repo_root / "rust" / "target" / "release" / binary_name,
            repo_root / "build" / "native" / library_name,
        ),
    ]


def _bundled_binary() -> pathlib.Path | None:
    bundled = pathlib.Path(__file__).resolve().parent / "_bin" / _executable_name()
    if bundled.is_file():
        return bundled
    return None


def _installed_candidates() -> list[pathlib.Path]:
    binary_name = _executable_name()
    candidates: list[pathlib.Path] = []
    custom_dir = os.environ.get(INSTALL_DIR_ENV, "").strip()
    if custom_dir:
        candidates.append(pathlib.Path(custom_dir) / binary_name)
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(pathlib.Path(local_app_data) / "swage" / "bin" / binary_name)
    candidates.append(pathlib.Path.home() / ".local" / "bin" / binary_name)
    which_hit = shutil.which("swage")
    if which_hit:
        candidates.append(pathlib.Path(which_hit))
    return candidates


def verify_sha256(file_path: pathlib.Path, expected_hex: str) -> None:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    actual_hex = digest.hexdigest().lower()
    target_hex = expected_hex.strip().lower()
    if actual_hex != target_hex:
        raise RuntimeError(
            f"SHA-256 mismatch for {file_path.name}: expected {target_hex}, got {actual_hex}"
        )


def parse_checksum(sums_text: str, asset_name: str) -> str:
    for raw_line in sums_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            name = parts[-1].lstrip("*")
            if name == asset_name:
                return parts[0].lower()
    raise RuntimeError(f"Checksum entry for '{asset_name}' not found in SHA256SUMS.txt")


def _download_file(url: str, destination: pathlib.Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": f"swage-ai/{DEFAULT_VERSION}"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _extract_bundle(archive_path: pathlib.Path, destination_dir: pathlib.Path) -> pathlib.Path:
    binary_name = _executable_name()
    library_name = _native_lib_name()
    with tempfile.TemporaryDirectory(prefix="swage-extract-") as extract_root_str:
        extract_root = pathlib.Path(extract_root_str)
        if archive_path.name.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(extract_root)
        elif archive_path.name.endswith(".tar.gz"):
            with tarfile.open(archive_path, "r:gz") as archive:
                archive.extractall(extract_root)
        else:
            raise RuntimeError(f"Unsupported archive format: {archive_path.name}")

        found_binary: pathlib.Path | None = None
        found_library: pathlib.Path | None = None
        for entry in extract_root.rglob("*"):
            if entry.is_file() and entry.name == binary_name:
                found_binary = entry
            elif entry.is_file() and entry.name == library_name:
                found_library = entry
        if found_binary is None or found_library is None:
            raise RuntimeError(
                f"Archive {archive_path.name} is missing {binary_name} or {library_name}"
            )

        destination_dir.mkdir(parents=True, exist_ok=True)
        target_binary = destination_dir / binary_name
        target_library = destination_dir / library_name
        shutil.copy2(found_binary, target_binary)
        shutil.copy2(found_library, target_library)
        if os.name != "nt":
            mode = target_binary.stat().st_mode
            target_binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return target_binary


def download_release(version: str | None = None, destination_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Download and SHA-256 verify the prebuilt swage release binary."""
    asset_name = _platform_asset()
    base_url = _release_base(version)
    tag_name = (version or DEFAULT_VERSION).strip()
    if tag_name != "latest" and not tag_name.startswith("v"):
        tag_name = f"v{tag_name}"
    target_dir = destination_dir or (_cache_root() / tag_name)
    binary_path = target_dir / _executable_name()
    library_path = target_dir / _native_lib_name()
    if binary_path.is_file() and library_path.is_file():
        return binary_path

    with tempfile.TemporaryDirectory(prefix="swage-download-") as temp_str:
        temp_dir = pathlib.Path(temp_str)
        archive_path = temp_dir / asset_name
        sums_path = temp_dir / "SHA256SUMS.txt"
        _download_file(f"{base_url}/{asset_name}", archive_path)
        _download_file(f"{base_url}/SHA256SUMS.txt", sums_path)
        expected_hash = parse_checksum(sums_path.read_text(encoding="utf-8"), asset_name)
        verify_sha256(archive_path, expected_hash)
        return _extract_bundle(archive_path, target_dir)


def resolve_binary(*, auto_download: bool = True, version: str | None = None) -> pathlib.Path:
    """Resolve the native swage binary, downloading it once when needed."""
    bundled = _bundled_binary()
    if bundled is not None:
        return bundled

    explicit = os.environ.get(BINARY_ENV, "").strip()
    if explicit:
        explicit_path = pathlib.Path(explicit).expanduser().resolve()
        if not explicit_path.is_file():
            raise FileNotFoundError(f"{BINARY_ENV} does not exist: {explicit_path}")
        return explicit_path

    for binary_candidate, _ in _checkout_candidates():
        if binary_candidate.is_file() and not _is_python_wrapper_script(binary_candidate):
            return binary_candidate

    tag_name = (version or DEFAULT_VERSION).strip()
    if tag_name != "latest" and not tag_name.startswith("v"):
        tag_name = f"v{tag_name}"
    cached = _cache_root() / tag_name / _executable_name()
    if cached.is_file() and _has_sibling_native_lib(cached):
        return cached

    for candidate in _installed_candidates():
        if (
            candidate.is_file()
            and not _is_python_wrapper_script(candidate)
            and _has_sibling_native_lib(candidate)
        ):
            return candidate.resolve()

    if auto_download:
        return download_release(version=version)

    raise FileNotFoundError(
        "Native swage binary not found. Install a platform wheel, set SWAGE_BIN, "
        "or call swage_ai.ensure_installed()."
    )


def resolve_native_lib(binary_path: pathlib.Path | None = None) -> pathlib.Path | None:
    """Find the sibling CUDA shared library for a resolved swage binary."""
    if binary_path is not None:
        sibling = binary_path.parent / _native_lib_name()
        if sibling.is_file():
            return sibling
    for checkout_binary, checkout_library in _checkout_candidates():
        if binary_path is not None and binary_path.resolve() == checkout_binary.resolve():
            if checkout_library.is_file():
                return checkout_library
    return None


def binary_path(*, auto_download: bool = True, version: str | None = None) -> pathlib.Path:
    """Return the path to the native swage executable."""
    return resolve_binary(auto_download=auto_download, version=version)


def ensure_installed(*, version: str | None = None) -> pathlib.Path:
    """Ensure the native swage binary is present locally and return its path."""
    return resolve_binary(auto_download=True, version=version)
