"""Hash each input once, preserving the order of checkpoint signatures."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


def weight_files(base):
    """Validate a local shard map before opening any model files."""
    base = Path(base).resolve()
    index = base / "model.safetensors.index.json"
    if not index.is_file():
        return [base / "model.safetensors"], None
    mapping = json.loads(index.read_text(encoding="utf8"))["weight_map"]
    paths = []
    for name in sorted(set(mapping.values())):
        path = base / name
        if (path.name != name or path.suffix != ".safetensors" or ":" in name
                or "\\" in name or path.resolve().parent != base):
            raise ValueError("Invalid local safetensors shard path")
        paths.append(path)
    return paths, mapping


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprints(paths):
    if len(paths) < 2:
        return list(map(fingerprint, paths))
    # Independent files preserve the old SHA-256 values and checkpoint order.
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fingerprint, paths))


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class WeightSource:
    def __init__(self, base):
        self.base = Path(base).resolve()
        self.shards, self.mapping = weight_files(self.base)
        self.paths = [self.base/"config.json", self.base/"tokenizer.json"]
        if self.mapping is not None:
            self.paths.append(self.base/"model.safetensors.index.json")
        self.paths.extend(self.shards)
        self.state = [identity(path) for path in self.paths]
        self.hashes = fingerprints(self.paths)
        self.verify(self.base)
        manifest = {path.name: digest for path, digest in zip(self.paths, self.hashes)}
        self.digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()

    def verify(self, base):
        if (self.base != Path(base).resolve() or self.state != [identity(path) for path in self.paths]
                or (self.shards, self.mapping) != weight_files(self.base)):
            raise ValueError("Base changed during initialization. Restart with a stable checkpoint.")
