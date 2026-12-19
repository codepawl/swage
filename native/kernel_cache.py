"""Local CUDA tuning hints. Store integers only, never weights or executable plans."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def default_directory():
    root = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
    return (Path(root) if root else Path.home() / ".cache") / "swage" / "kernels"


class KernelCache:
    def __init__(self, directory, identity, layout, graph, runtime, library):
        self.path = None
        self.attention = -1
        self.projections = []
        self.status = "disabled"
        if directory is None:
            return
        try:
            stat = Path(library).stat()
            key = [1, identity, layout, bool(graph), runtime, stat.st_size, stat.st_mtime_ns]
            name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
            self.path = Path(directory) / (name + ".json")
            self.status = "miss"
            if not self.path.exists():
                return
            with self.path.open("rb") as f:
                raw = f.read(4097)
            if len(raw) > 4096:
                raise ValueError("oversize")
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("key") != name:
                raise ValueError("wrong key")
            attention, hints = data["attention"], data["projections"]
            if (type(attention) is not int or attention not in range(-1, 3)
                    or not isinstance(hints, list) or len(hints) > 16):
                raise ValueError("invalid plan")
            for row in hints:
                if (not isinstance(row, list) or len(row) != 4 or any(type(i) is not int for i in row)
                        or row[0] not in (0, 1) or not 0 < row[1] <= 2**20
                        or not 0 < row[2] <= 2**20 or not -1 <= row[3] < 12):
                    raise ValueError("invalid projection")
            self.attention, self.projections = attention, hints
            self.status = "hit"
        except (OSError, KeyError, ValueError, RecursionError):
            self.status = "invalid"

    def save(self, attention, projections):
        if self.path is None:
            return
        if self.status == "hit" and (attention, projections) == (self.attention, self.projections):
            return
        path = self.path
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
                tmp = Path(f.name)
                json.dump(dict(key=path.stem, attention=attention, projections=projections), f)
            tmp.replace(path)
        except OSError:
            self.status = "write_failed"
            if tmp:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
