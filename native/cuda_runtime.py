"""Automatic SHA-256-verified CUDA runtime downloader and cache (stdlib only)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile


DEFAULT_PYPI_ENDPOINT = "https://pypi.org"
USER_AGENT = "swage-cuda"
STREAM_CHUNK_BYTES = 1024 * 1024
PROGRESS_STEP_BYTES = 32 * 1024 * 1024
SUPPORTED_MAJORS = (13, 12)


@dataclass(frozen=True)
class RuntimeRequirement:
    major: int
    libraries: tuple[str, ...]


@dataclass(frozen=True)
class SelectedWheel:
    filename: str
    version: str
    url: str
    sha256: str
    size: int | None


@dataclass(frozen=True)
class _PackageRequest:
    package_name: str
    libraries: tuple[str, ...]


def detect_runtime_requirement_from_bytes(
    payload: bytes,
    is_windows: bool | None = None,
) -> RuntimeRequirement | None:
    """Detect required CUDA runtime major version and libraries from binary bytes."""
    target_windows = (sys.platform == "win32") if is_windows is None else is_windows
    lowered = payload.lower()
    for major in SUPPORTED_MAJORS:
        if target_windows:
            cublas_name = f"cublas64_{major}.dll"
            cublas_lt_name = f"cublasLt64_{major}.dll"
            cudart_name = f"cudart64_{major}.dll"
        else:
            cublas_name = f"libcublas.so.{major}"
            cublas_lt_name = f"libcublasLt.so.{major}"
            cudart_name = f"libcudart.so.{major}"
        has_cublas = cublas_name.lower().encode("ascii") in lowered
        has_cublas_lt = cublas_lt_name.lower().encode("ascii") in lowered
        has_cudart = cudart_name.lower().encode("ascii") in lowered
        if has_cublas or has_cublas_lt or has_cudart:
            libraries: list[str] = []
            if has_cudart:
                libraries.append(cudart_name)
            if has_cublas or has_cublas_lt:
                libraries.append(cublas_lt_name)
                libraries.append(cublas_name)
            return RuntimeRequirement(major=major, libraries=tuple(libraries))
    return None


def detect_runtime_requirement(library_path: Path) -> RuntimeRequirement | None:
    try:
        payload = Path(library_path).read_bytes()
    except OSError:
        return None
    return detect_runtime_requirement_from_bytes(payload)


def cache_root_dir() -> Path:
    override = os.environ.get("SWAGE_CACHE_DIR")
    if override:
        return Path(override)
    env_var = "LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME"
    base = os.environ.get(env_var)
    if base:
        return Path(base) / "swage"
    return Path.home() / ".cache" / "swage"


def default_cuda_runtime_dir(major: int) -> Path:
    return cache_root_dir() / "cuda-rt" / f"cu{major}"


def auto_fetch_disabled() -> bool:
    no_auto = os.environ.get("SWAGE_NO_AUTO_CUDA", "").strip().lower() in ("1", "true", "yes")
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    return no_auto or offline


def _pypi_endpoint() -> str:
    raw = os.environ.get("SWAGE_PYPI_ENDPOINT", "").strip()
    return (raw or DEFAULT_PYPI_ENDPOINT).rstrip("/")


def _has_all_libraries(directory: Path, libraries: tuple[str, ...] | list[str]) -> bool:
    if not directory.is_dir():
        return False
    for name in libraries:
        candidate = directory / name
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            return False
    return True


def cached_runtime_dir(requirement: RuntimeRequirement) -> Path | None:
    directory = default_cuda_runtime_dir(requirement.major)
    if _has_all_libraries(directory, requirement.libraries):
        return directory
    return None


def _package_requests(requirement: RuntimeRequirement) -> list[_PackageRequest]:
    cudart_libs = tuple(name for name in requirement.libraries if "cudart" in name.lower())
    cublas_libs = tuple(name for name in requirement.libraries if "cublas" in name.lower())
    requests: list[_PackageRequest] = []
    if cudart_libs:
        package_name = (
            "nvidia-cuda-runtime-cu12" if requirement.major == 12 else "nvidia-cuda-runtime"
        )
        requests.append(_PackageRequest(package_name=package_name, libraries=cudart_libs))
    if cublas_libs:
        package_name = "nvidia-cublas-cu12" if requirement.major == 12 else "nvidia-cublas"
        requests.append(_PackageRequest(package_name=package_name, libraries=cublas_libs))
    return requests


def _parse_stable_version(version_text: str) -> tuple[int, ...] | None:
    if not version_text:
        return None
    segments = version_text.split(".")
    if any(not segment or not segment.isascii() or not segment.isdigit() for segment in segments):
        return None
    return tuple(int(segment) for segment in segments)


def _wheel_platform_rank(filename: str, is_windows: bool) -> int | None:
    lowered = filename.lower()
    if not lowered.endswith(".whl"):
        return None
    if is_windows:
        return 10 if lowered.endswith("-win_amd64.whl") else None
    if "manylinux" in lowered and "x86_64" in lowered and "aarch64" not in lowered:
        if "manylinux_2_27_x86_64" in lowered:
            return 30
        if "manylinux_2_17_x86_64" in lowered or "manylinux2014_x86_64" in lowered:
            return 20
        return 10
    return None


def select_pypi_wheel(
    metadata: dict,
    is_windows: bool,
    expected_major: int,
) -> SelectedWheel:
    releases = metadata.get("releases")
    if not isinstance(releases, dict):
        raise RuntimeError("PyPI metadata is missing releases")
    best_key: tuple[tuple[int, ...], int, str] | None = None
    best_wheel: SelectedWheel | None = None
    for version_text, files in releases.items():
        parsed_version = _parse_stable_version(version_text)
        if parsed_version is None or parsed_version[0] != expected_major:
            continue
        if not isinstance(files, list):
            continue
        for entry in files:
            if not isinstance(entry, dict):
                continue
            if entry.get("yanked"):
                continue
            if entry.get("packagetype") != "bdist_wheel":
                continue
            filename = entry.get("filename")
            url = entry.get("url")
            digests = entry.get("digests")
            sha256 = digests.get("sha256") if isinstance(digests, dict) else None
            if not isinstance(filename, str) or not isinstance(url, str) or not isinstance(sha256, str):
                continue
            rank = _wheel_platform_rank(filename, is_windows)
            if rank is None:
                continue
            sha_lower = sha256.lower()
            if len(sha_lower) != 64 or any(ch not in "0123456789abcdef" for ch in sha_lower):
                continue
            raw_size = entry.get("size")
            size_value = raw_size if isinstance(raw_size, int) and raw_size >= 0 else None
            key = (parsed_version, rank, filename)
            if best_key is None or key > best_key:
                best_key = key
                best_wheel = SelectedWheel(
                    filename=filename,
                    version=version_text,
                    url=url,
                    sha256=sha_lower,
                    size=size_value,
                )
    if best_wheel is None:
        raise RuntimeError(
            f"No matching CUDA {expected_major} wheel found in PyPI metadata for this platform"
        )
    return best_wheel


def _safe_temp_wheel_name(filename: str) -> str:
    basename = Path(filename).name
    if basename != filename or "/" in filename or "\\" in filename or ":" in filename or ".." in filename:
        raise RuntimeError(f"Unsafe wheel filename: {filename!r}")
    return f"{basename}.tmp"


def _download_wheel_with_sha256(wheel: SelectedWheel, temp_path: Path) -> None:
    request = urllib.request.Request(wheel.url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    downloaded = 0
    next_report = PROGRESS_STEP_BYTES
    with urllib.request.urlopen(request, timeout=120) as response:
        header_length = response.headers.get("Content-Length")
        expected_size = int(header_length) if header_length and header_length.isdigit() else wheel.size
        with open(temp_path, "wb") as output_file:
            while True:
                chunk = response.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                output_file.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    done_mb = downloaded / (1024.0 * 1024.0)
                    if expected_size and expected_size > 0:
                        total_mb = expected_size / (1024.0 * 1024.0)
                        percent = (downloaded * 100.0) / expected_size
                        print(
                            f"[swage] Downloading {wheel.filename}: {done_mb:.1f} / {total_mb:.1f} MB ({percent:.0f}%)",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        print(
                            f"[swage] Downloading {wheel.filename}: {done_mb:.1f} MB",
                            file=sys.stderr,
                            flush=True,
                        )
                    next_report = downloaded + PROGRESS_STEP_BYTES
    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != wheel.sha256:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {wheel.filename}: expected {wheel.sha256}, got {actual_sha256}"
        )


def _extract_wanted_libraries(
    wheel_path: Path,
    cache_dir: Path,
    wanted_libraries: tuple[str, ...],
) -> None:
    wanted_by_lower = {name.lower(): name for name in wanted_libraries}
    extracted: set[str] = set()
    with zipfile.ZipFile(wheel_path, "r") as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            normalized = member.filename.replace("\\", "/")
            basename = normalized.rsplit("/", 1)[-1]
            canonical_name = wanted_by_lower.get(basename.lower())
            if canonical_name is None:
                continue
            final_path = cache_dir / canonical_name
            part_path = cache_dir / f"{canonical_name}.part"
            try:
                with archive.open(member, "r") as source, open(part_path, "wb") as destination:
                    shutil.copyfileobj(source, destination, length=STREAM_CHUNK_BYTES)
                os.replace(part_path, final_path)
            except BaseException:
                part_path.unlink(missing_ok=True)
                raise
            extracted.add(canonical_name)
    missing = [name for name in wanted_libraries if name not in extracted]
    if missing:
        raise RuntimeError(
            f"Wheel {wheel_path} did not contain expected CUDA libraries: {missing}"
        )


def ensure_cuda_runtime_in_dir(
    requirement: RuntimeRequirement,
    cache_dir: Path,
    endpoint: str,
    is_windows: bool,
) -> Path:
    if _has_all_libraries(cache_dir, requirement.libraries):
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    endpoint_clean = endpoint.rstrip("/")
    for package_request in _package_requests(requirement):
        if _has_all_libraries(cache_dir, package_request.libraries):
            continue
        metadata_url = f"{endpoint_clean}/pypi/{package_request.package_name}/json"
        meta_req = urllib.request.Request(metadata_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(meta_req, timeout=30) as response:
            metadata = json.loads(response.read().decode("utf-8"))
        wheel = select_pypi_wheel(metadata, is_windows=is_windows, expected_major=requirement.major)
        temp_path = cache_dir / _safe_temp_wheel_name(wheel.filename)
        size_text = f"{wheel.size / (1024.0 * 1024.0):.1f} MB" if wheel.size is not None else "unknown size"
        print(
            f"[swage] Fetching {package_request.package_name} {wheel.version} ({size_text})...",
            file=sys.stderr,
            flush=True,
        )
        try:
            _download_wheel_with_sha256(wheel, temp_path)
            _extract_wanted_libraries(temp_path, cache_dir, package_request.libraries)
        finally:
            temp_path.unlink(missing_ok=True)
    if not _has_all_libraries(cache_dir, requirement.libraries):
        raise RuntimeError(
            f"CUDA {requirement.major} runtime cache at {cache_dir} is incomplete after download"
        )
    return cache_dir


def ensure_cuda_runtime(library_path: Path) -> Path:
    requirement = detect_runtime_requirement(library_path)
    if requirement is None:
        raise RuntimeError(
            f"Could not detect CUDA runtime version required by {library_path}"
        )
    cache_dir = default_cuda_runtime_dir(requirement.major)
    if _has_all_libraries(cache_dir, requirement.libraries):
        return cache_dir
    if auto_fetch_disabled():
        names = ", ".join(requirement.libraries)
        raise RuntimeError(
            f"CUDA {requirement.major} runtime libraries ({names}) are missing and auto-download is disabled "
            f"(SWAGE_NO_AUTO_CUDA or HF_HUB_OFFLINE is set). Install CUDA Toolkit {requirement.major} or unset those variables."
        )
    print(
        f"[swage] CUDA {requirement.major} runtime libraries not found locally. Downloading official NVIDIA wheels to {cache_dir} "
        "(one-time cache, set SWAGE_NO_AUTO_CUDA=1 to disable).",
        file=sys.stderr,
        flush=True,
    )
    return ensure_cuda_runtime_in_dir(
        requirement,
        cache_dir=cache_dir,
        endpoint=_pypi_endpoint(),
        is_windows=(sys.platform == "win32"),
    )
