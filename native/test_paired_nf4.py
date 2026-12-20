"""Reject incomplete matches before reporting long training results."""
from hashlib import sha256
import json
import unittest

from report_paired_nf4 import summarize


def reports():
    rows = []
    score = dict(loss=0., perplexity=1., block_losses=[0.]*2)
    for seed in (19, 37):
        for engine in ("swage", "unsloth"):
            recipe = dict(seed=seed, adapter_seed=seed+1, length=8192, batch=1, steps=256)
            policy = dict(seed=seed+1, host_layers=12) if engine == "swage" else {}
            identity = dict(engine=engine, recipe=recipe, policy=policy)
            signature = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            previous = None
            for stop in (64, 128, 192, 256):
                validation = [dict(step=step, valid=score) for step in ([0, stop] if stop == 64 else [stop])]
                for item in validation:
                    if item["step"] in (0, 256):
                        item["test"] = dict(score, block_losses=[0.]*4)
                duration = 1. if engine == "swage" else 2.
                current = sha256(f"{seed}-{stop}-{engine}".encode()).hexdigest()
                rows.append(dict(**identity, signature=signature, initial_sha256="a"*64,
                                 trainable=10, projections=7, torch_imported=engine=="unsloth",
                                 model="example", gpu="example", exit_code=0, checkpointing=True,
                                 start_step=stop-64, step=stop, previous_sha256=previous,
                                 checkpoint_sha256=current, labelled_tokens=64*8192, batches_sha256="b"*64,
                                 losses=[1.]*64, seconds=[duration]*64, updates_s=64*duration,
                                 wall_s=64*duration+1, activity=[{}]*64, validation=validation,
                                 dedicated_peak_bytes=5_999_999_999, shared_peak_bytes=1,
                                 host_peak_working_set_bytes=4_000_000_000))
                previous = current
    return rows


class MatchedTests(unittest.TestCase):
    def test_thresholds_and_complete_pairs(self):
        pairs = summarize(reversed(reports()))["pairs"]
        self.assertEqual(len(pairs), 2)
        for pair in pairs:
            self.assertEqual(pair["speed_ratio"], 2.)
            native = pair["metrics"]["swage"]
            self.assertTrue(native["below_6gb_vram"])
            self.assertFalse(native["below_4gb_ram"])
            self.assertEqual(native["targets"], 2_097_152)

    def test_inconsistent_runs(self):
        for key, value in (("previous_sha256", None), ("batches_sha256", "f"*64),
                           ("initial_sha256", "c"*64), ("step", 100), ("seconds", [1.]),
                           ("host_peak_working_set_bytes", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = reports()
                rows[1][key] = value
                summarize(rows)
        rows = reports()
        rows[1]["validation"][0]["test"] = {}
        with self.assertRaisesRegex(ValueError, "intermediate"):
            summarize(rows)
        with self.assertRaisesRegex(ValueError, "distinct"):
            summarize(reports()[:8])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(reports()[:-1])
        rows = reports()
        rows[0]["policy"] = dict(seed=rows[0]["recipe"]["adapter_seed"], host_layers=14)
        rows[0]["signature"] = sha256(json.dumps(
            {key: rows[0][key] for key in ("recipe", "engine", "policy")}, sort_keys=True).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Different policies"):
            summarize(rows)
        rows = reports()
        rows[0]["policy"] = dict(seed=999, host_layers=12)
        rows[0]["signature"] = sha256(json.dumps(
            {key: rows[0][key] for key in ("recipe", "engine", "policy")}, sort_keys=True).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Policy seed"):
            summarize(rows)
