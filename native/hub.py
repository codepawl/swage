"""Download and cache HuggingFace safetensors checkpoints using only the standard library."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request


REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
COMMIT_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{7,64}$")
CHUNK_BYTES = 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = "swage-cuda"


def is_repo_id(reference):
    """Return True when reference looks like an org/model HuggingFace repo ID."""
    text = str(reference)
    if not text or text.startswith((".", "/", "~")) or "\\" in text or ":" in text:
        return False
    if Path(text).exists():
        return False
    return bool(REPO_ID_PATTERN.fullmatch(text))


def default_models_directory():
    override = os.environ.get("SWAGE_CACHE_DIR")
    if override:
        return Path(override) / "models"
    root = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
    return (Path(root) if root else Path.home() / ".cache") / "swage" / "models"


def hub_endpoint():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def hub_token(explicit=None):
    return explicit or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def is_offline():
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _safe_filename(filename):
    if (not isinstance(filename, str) or not filename or "/" in filename
            or "\\" in filename or ":" in filename or ".." in filename
            or Path(filename).name != filename):
        raise ValueError(f"Unsafe repository filename: {filename!r}")
    return filename


def _safe_ref_key(revision):
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", revision)
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid revision name: {revision!r}")
    return cleaned


def _repo_cache_root(repo_id, cache_dir):
    base = Path(cache_dir) if cache_dir is not None else default_models_directory()
    org, name = repo_id.split("/", 1)
    return base / f"{org}--{name}"


def _auth_headers(token):
    headers = {"User-Agent": USER_AGENT}
    resolved = hub_token(token)
    if resolved:
        headers["Authorization"] = f"Bearer {resolved}"
    return headers


def _fetch_metadata(repo_id, revision, token):
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    encoded_revision = urllib.parse.quote(revision, safe="")
    url = f"{hub_endpoint()}/api/models/{encoded_repo}/revision/{encoded_revision}"
    request = urllib.request.Request(url, headers=_auth_headers(token))
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf8"))
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            raise RuntimeError(
                f"Access denied for {repo_id} (HTTP {error.code}). Set HF_TOKEN for gated or private models."
            ) from error
        if error.code == 404:
            raise FileNotFoundError(
                f"Model {repo_id} at revision {revision} was not found at {hub_endpoint()}."
            ) from error
        raise RuntimeError(f"Failed to query {repo_id} (HTTP {error.code}).") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Network error querying {repo_id}: {error.reason}") from error
    commit = payload.get("sha")
    if not isinstance(commit, str) or not COMMIT_SHA_PATTERN.fullmatch(commit):
        commit = _safe_ref_key(revision)
    siblings = {}
    for entry in payload.get("siblings") or []:
        name = entry.get("rfilename")
        if not isinstance(name, str) or "/" in name or "\\" in name or ":" in name:
            continue
        lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
        siblings[name] = {
            "size": lfs.get("size", entry.get("size")),
            "sha256": lfs.get("sha256"),
        }
    return commit, siblings


def _resolve_cached_commit(repo_root, revision):
    ref_file = repo_root / "refs" / f"{_safe_ref_key(revision)}.txt"
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf8").strip()
    direct = repo_root / _safe_ref_key(revision)
    if direct.is_dir():
        return direct.name
    return None


def _write_ref(repo_root, revision, commit):
    refs_dir = repo_root / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_path = refs_dir / f"{_safe_ref_key(revision)}.txt"
    temp_path = ref_path.with_suffix(".tmp")
    temp_path.write_text(commit, encoding="utf8")
    temp_path.replace(ref_path)


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(path, expected_size, expected_sha256):
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(
            f"Size mismatch for {path.name}: expected {expected_size}, got {path.stat().st_size}"
        )
    if expected_sha256 is not None:
        actual = _file_sha256(path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"Checksum mismatch for {path.name}: expected {expected_sha256}, got {actual}")


def _download_file(repo_id, commit, filename, destination, *, expected_size=None, expected_sha256=None, token=None):
    _safe_filename(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if expected_size is None or destination.stat().st_size == expected_size:
            return False
    encoded_repo = urllib.parse.quote(repo_id, safe="/")
    encoded_commit = urllib.parse.quote(commit, safe="")
    encoded_file = urllib.parse.quote(filename, safe="")
    url = f"{hub_endpoint()}/{encoded_repo}/resolve/{encoded_commit}/{encoded_file}"
    part_path = destination.with_name(destination.name + ".part")
    offset = part_path.stat().st_size if part_path.is_file() else 0
    headers = _auth_headers(token)
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status = getattr(response, "status", 200)
            resumed = status == 206 and offset > 0
            mode = "ab" if resumed else "wb"
            received = offset if resumed else 0
            digest = None if resumed else hashlib.sha256()
            content_length = response.headers.get("Content-Length")
            total = (int(content_length) + received) if content_length and content_length.isdigit() else expected_size
            next_report = 0
            with part_path.open(mode) as output_stream:
                while chunk := response.read(CHUNK_BYTES):
                    output_stream.write(chunk)
                    if digest is not None:
                        digest.update(chunk)
                    received += len(chunk)
                    if total and total >= 16 * CHUNK_BYTES and received >= next_report:
                        percent = 100.0 * received / total
                        print(f"[download] {filename}: {percent:5.1f}% ({received / 1e6:.1f} / {total / 1e6:.1f} MB)",
                              file=sys.stderr, flush=True)
                        next_report = received + 16 * CHUNK_BYTES
            if expected_size is not None and received != expected_size:
                part_path.unlink(missing_ok=True)
                raise ValueError(f"Size mismatch for {filename}: expected {expected_size}, got {received}")
            if expected_sha256 is not None:
                actual_hash = _file_sha256(part_path) if digest is None else digest.hexdigest()
                if actual_hash.lower() != expected_sha256.lower():
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Checksum mismatch for {filename}: expected {expected_sha256}, got {actual_hash}"
                    )
    except urllib.error.HTTPError as error:
        if error.code == 416 and expected_size is not None and offset == expected_size:
            _verify_file(part_path, expected_size, expected_sha256)
        elif error.code in (401, 403):
            raise RuntimeError(
                f"Access denied downloading {filename} from {repo_id} (HTTP {error.code}). Set HF_TOKEN."
            ) from error
        else:
            raise RuntimeError(f"Failed downloading {filename} from {repo_id} (HTTP {error.code}).") from error
    part_path.replace(destination)
    return True


def _snapshot_complete(target_dir, expected_files):
    manifest_path = target_dir / "snapshot.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    if expected_files is not None and set(files) != set(expected_files):
        return None
    for name, expected_size in files.items():
        candidate = target_dir / _safe_filename(name)
        if not candidate.is_file():
            return None
        if expected_size is not None and candidate.stat().st_size != expected_size:
            return None
    return manifest


def _validated_shards(index_path):
    weight_map = json.loads(index_path.read_text(encoding="utf8"))["weight_map"]
    shards = []
    for name in sorted(set(weight_map.values())):
        _safe_filename(name)
        if not name.endswith(".safetensors"):
            raise ValueError(f"Invalid safetensors shard name: {name!r}")
        shards.append(name)
    if not shards:
        raise ValueError("Index contains no safetensors shards")
    return shards


def fetch_config(reference, *, revision=None, cache_dir=None, token=None):
    """Read config.json from a local directory or fetch only config.json from HuggingFace Hub."""
    local = Path(reference)
    if local.is_dir():
        return json.loads((local / "config.json").read_text(encoding="utf8"))
    repo_text = reference.as_posix() if isinstance(reference, Path) else str(reference)
    if not is_repo_id(repo_text):
        raise FileNotFoundError(f"Local model directory not found: {reference}")
    reference = repo_text
    requested = revision or "main"
    repo_root = _repo_cache_root(reference, cache_dir)
    if is_offline():
        cached_commit = _resolve_cached_commit(repo_root, requested)
        if not cached_commit:
            raise RuntimeError(f"Model {reference} ({requested}) is not cached and HF_HUB_OFFLINE is enabled.")
        config_path = repo_root / cached_commit / "config.json"
        if not config_path.is_file():
            raise RuntimeError(f"Cached config.json missing for {reference} ({cached_commit}).")
        return json.loads(config_path.read_text(encoding="utf8"))
    commit, siblings = _fetch_metadata(reference, requested, token)
    if "config.json" not in siblings:
        raise ValueError(f"Repository {reference} does not contain config.json.")
    target_dir = repo_root / commit
    config_path = target_dir / "config.json"
    info = siblings["config.json"]
    _download_file(
        reference, commit, "config.json", config_path,
        expected_size=info["size"], expected_sha256=info["sha256"], token=token,
    )
    _write_ref(repo_root, requested, commit)
    return json.loads(config_path.read_text(encoding="utf8"))


def download_model(repo_id, *, revision="main", cache_dir=None, output=None, token=None):
    """Download config, tokenizer, and safetensors weights from HuggingFace Hub without PyTorch."""
    if not is_repo_id(repo_id):
        raise ValueError(f"Expected a HuggingFace repo ID like org/model, got {repo_id!r}")
    requested = revision or "main"
    repo_root = _repo_cache_root(repo_id, cache_dir)
    if is_offline():
        if output is not None:
            manifest = _snapshot_complete(Path(output), None)
            if manifest is not None:
                return dict(repo_id=repo_id, revision=manifest["revision"], path=str(Path(output)),
                            files=sorted(manifest["files"]), cached=True)
        cached_commit = _resolve_cached_commit(repo_root, requested)
        if not cached_commit:
            raise RuntimeError(f"Model {repo_id} ({requested}) is not cached and HF_HUB_OFFLINE is enabled.")
        target_dir = repo_root / cached_commit
        manifest = _snapshot_complete(target_dir, None)
        if manifest is None:
            raise RuntimeError(f"Cached snapshot for {repo_id} ({cached_commit}) is incomplete.")
        return dict(repo_id=repo_id, revision=manifest["revision"], path=str(target_dir),
                    files=sorted(manifest["files"]), cached=True)
    commit, siblings = _fetch_metadata(repo_id, requested, token)
    target_dir = Path(output) if output is not None else repo_root / commit
    for required in ("config.json", "tokenizer.json"):
        if required not in siblings:
            raise ValueError(f"Repository {repo_id} is missing {required}.")
    downloaded_any = False
    file_sizes = {}
    for metadata_name in ("config.json", "tokenizer.json"):
        info = siblings[metadata_name]
        changed = _download_file(
            repo_id, commit, metadata_name, target_dir / metadata_name,
            expected_size=info["size"], expected_sha256=info["sha256"], token=token,
        )
        downloaded_any = downloaded_any or changed
        file_sizes[metadata_name] = (target_dir / metadata_name).stat().st_size
    if "tokenizer_config.json" in siblings:
        info = siblings["tokenizer_config.json"]
        changed = _download_file(
            repo_id, commit, "tokenizer_config.json", target_dir / "tokenizer_config.json",
            expected_size=info["size"], expected_sha256=info["sha256"], token=token,
        )
        downloaded_any = downloaded_any or changed
        file_sizes["tokenizer_config.json"] = (target_dir / "tokenizer_config.json").stat().st_size
    if "model.safetensors.index.json" in siblings:
        index_info = siblings["model.safetensors.index.json"]
        index_path = target_dir / "model.safetensors.index.json"
        changed = _download_file(
            repo_id, commit, "model.safetensors.index.json", index_path,
            expected_size=index_info["size"], expected_sha256=index_info["sha256"], token=token,
        )
        downloaded_any = downloaded_any or changed
        file_sizes["model.safetensors.index.json"] = index_path.stat().st_size
        weight_names = _validated_shards(index_path)
    elif "model.safetensors" in siblings:
        weight_names = ["model.safetensors"]
    else:
        raise ValueError(f"Repository {repo_id} does not contain safetensors weights.")
    for weight_name in weight_names:
        if weight_name not in siblings:
            raise ValueError(f"Shard {weight_name} listed in index is missing from {repo_id}.")
        info = siblings[weight_name]
        changed = _download_file(
            repo_id, commit, weight_name, target_dir / weight_name,
            expected_size=info["size"], expected_sha256=info["sha256"], token=token,
        )
        downloaded_any = downloaded_any or changed
        file_sizes[weight_name] = (target_dir / weight_name).stat().st_size
    manifest_path = target_dir / "snapshot.json"
    temp_manifest = manifest_path.with_suffix(".tmp")
    temp_manifest.write_text(
        json.dumps({"repo_id": repo_id, "revision": commit, "files": file_sizes}, indent=2),
        encoding="utf8",
    )
    temp_manifest.replace(manifest_path)
    if output is None:
        _write_ref(repo_root, requested, commit)
    return dict(repo_id=repo_id, revision=commit, path=str(target_dir),
                files=sorted(file_sizes), cached=not downloaded_any)


def resolve_model(base, *, revision=None, cache_dir=None, token=None):
    """Return (local_path, repo_id, resolved_revision) for a local dir or HuggingFace repo ID."""
    local = Path(base)
    if local.exists():
        return local, None, None
    text = base.as_posix() if isinstance(base, Path) else str(base)
    if is_repo_id(text):
        info = download_model(text, revision=revision or "main", cache_dir=cache_dir, token=token)
        return Path(info["path"]), text, info["revision"]
    raise FileNotFoundError(f"Local model directory not found: {base}")
