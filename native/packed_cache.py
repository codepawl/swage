"""Local derived NF4 weights. Use a private directory on a trusted machine."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


# Bump when packing, layer ordering, block size or scale representation changes.
MAGIC = b"SWAGE-NF4-64-v2\0"
STRIPE = 64 << 20


def checksum(data):
    """Hash disjoint ranges, preserving order in the final digest."""
    def stripe(offset):
        return sha256(data[offset:offset+STRIPE]).digest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        return sha256(b"".join(pool.map(stripe, range(0, len(data), STRIPE)))).digest()


class PackedCache:
    def __init__(self, directory, source, sizes):
        self.source = source
        self.header = MAGIC + bytes.fromhex(source.digest)
        self.path = Path(directory) / (sha256(self.header).hexdigest() + ".nf4")
        self.codes = sizes["nf4_codes"]
        self.size = self.codes + sizes["nf4_absmax"]
        self.status = "miss"

    def restore(self, transfer):
        try:
            with self.path.open("rb") as stream:
                if (os.fstat(stream.fileno()).st_size != len(self.header) + 32 + self.size
                        or stream.read(len(self.header)) != self.header):
                    raise ValueError("Wrong layout")
                expected = stream.read(32)
                packed = np.memmap(stream, dtype=np.uint8, mode="r", offset=stream.tell(), shape=self.size)
                if checksum(packed) != expected:
                    raise ValueError("Corrupt payload")
                # Positive finite BF16 bit patterns sort below +Inf. This
                # also rejects negative scales and NaNs without a float copy.
                scales = packed[self.codes:].view(np.uint16)
                if scales.max() >= 0x7F80:
                    raise ValueError("Invalid scales")
        except FileNotFoundError:
            return False
        except (ValueError, OSError, MemoryError):
            self.status = "invalid"
            return False
        transfer(packed, False)
        self.status = "hit"
        return True

    def save(self, transfer):
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.path.parent).free < self.size + (64 << 20):
                self.status = "no_space"
                return
            packed = np.empty(self.size, dtype=np.uint8)
            transfer(packed, True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(self.header)
                stream.write(checksum(packed))
                stream.write(packed)
            self.source.verify(self.source.base)
            temporary.replace(self.path)
            self.status = "rebuilt" if self.status == "invalid" else "built"
        except (OSError, MemoryError):
            self.status = "write_failed"
        finally:
            if temporary:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
