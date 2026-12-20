"""Source identity, packed cache fallback and exact optimizer parity."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from decoder import Decoder, MappedShard, read_config
from packed_cache import checksum, MAGIC
from weight_source import WeightSource, fingerprint


class SourceTests(unittest.TestCase):
    def test_unaligned_table_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"shard"
            values = np.arange(21, dtype=np.uint16)
            values.tofile(path)
            shard = MappedShard(path, 2, ("first", "last"), [((3,), 3), ((1, 17), 17)], values.dtype)
            np.testing.assert_array_equal(shard["first"], values[1:4])
            pieces = []
            shard.transfer_table("last", (1, 17), lambda i, v: pieces.append((i, v.tolist())), window=7)
            self.assertEqual(pieces, [(0, list(range(4, 11))), (7, list(range(11, 18))), (14, [18, 19, 20])])
            with self.assertRaisesRegex(ValueError, "Invalid tensor"):
                shard.transfer_table("last", (17,), None)

    def test_sharded_signature_order_and_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for name in ("config.json", "tokenizer.json", "first.safetensors", "second.safetensors"):
                (base/name).write_bytes(name.encode())
            mapping = {"second": "second.safetensors", "first": "first.safetensors"}
            (base/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
            snapshot = WeightSource(base)
            self.assertEqual(snapshot.hashes, [fingerprint(path) for path in snapshot.paths])
            manifest = {path.name: fingerprint(path) for path in base.iterdir()}
            self.assertEqual(snapshot.digest, hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest())
            (base/"second.safetensors").write_bytes(b"new")
            self.assertNotEqual(snapshot.digest, WeightSource(base).digest)
            with self.assertRaisesRegex(ValueError, "changed"):
                snapshot.verify(base)


class PackedTests(unittest.TestCase):
    def test_packed_cache_and_repair(self):
        config = dict(model_type="qwen2", hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=192, num_hidden_layers=2, vocab_size=37, rms_norm_eps=1.e-6,
                      tie_word_embeddings=False, hidden_act="silu", max_position_embeddings=128)
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)/"base"
            cache = Path(folder)/"packed"
            with Decoder(config, 1, 8) as original:
                original.export(base, config, "tiny")
            config = read_config(base)
            (base/"tokenizer.json").write_text("{}")
            tokens = np.arange(8).reshape(1, 8)

            def result(directory, status, host=False):
                with Decoder(config, 1, 8, rank=4, base=base, bf16=True, flash=True, nf4=True,
                             backend="native", nf4_cache=directory, host_embeddings=host) as model:
                    self.assertEqual(model.profile["nf4_cache"], status)
                    self.assertEqual(model.profile["nf4_transfer_and_pack_s"] == 0, status == "hit")
                    loss, logits = model.run(tokens, tokens+1, last_logits=True)
                    return [loss, logits, *(model.read(key) for key in (*model.names, -1, -2))]

            expected = result(None, "disabled")
            def compare(*args):
                for actual, reference in zip(result(*args), expected, strict=True):
                    np.testing.assert_array_equal(actual, reference)

            compare(cache, "built")
            compare(cache, "hit", True)
            path, = cache.glob("*.nf4")
            original_bytes = path.read_bytes()
            for index in (0, len(original_bytes)-1):
                damaged = bytearray(original_bytes)
                damaged[index] ^= 1
                path.write_bytes(damaged)
                compare(cache, "rebuilt")
                self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(original_bytes[:16], MAGIC)
            # A valid checksum must never legitimize negative or nonfinite scales.
            for invalid in (0xbf80, 0x7f80, 0x7fc1):
                damaged = bytearray(original_bytes)
                damaged[-2:] = invalid.to_bytes(2, "little")
                damaged[48:80] = checksum(memoryview(damaged)[80:])
                path.write_bytes(damaged)
                compare(cache, "rebuilt")
                self.assertEqual(path.read_bytes(), original_bytes)
            path.write_bytes(b"short")
            compare(cache, "rebuilt")
            compare(path, "write_failed")
            (base/"tokenizer.json").write_text("{ }")
            compare(cache, "built")
            self.assertEqual(len(list(cache.glob("*.nf4"))), 2)
