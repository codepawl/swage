"""CPU checks for rotated NF4 summaries, including malformed runs."""
import copy
import unittest

from report_nf4 import gate_pairs, rotated


def examples():
    rows = []
    for r in range(3):
        for i in range(3):
            e = ("swage", "torch", "unsloth")[(r+i) % 3]
            dt = {"swage": .5, "torch": 1., "unsloth": 2.}[e]
            n = 34
            labelled = 2048*n - sum(j % 4 for j in range(n))
            run = dict(round=r+1, slot=i+1, exit_code=0, dedicated_peak_bytes=1 << 30,
                       shared_peak_bytes=0, initial_sha256="init", batches_sha256="batch",
                       trainable=10, projections=7, checkpointing=True, torch_imported=e != "swage",
                       seconds=[dt]*n, losses=[1.]*n, ready_s=1., model_load_s=.1, tuning_s=None,
                       labelled_tokens=labelled, labelled_tokens_s=labelled/(n*dt), first_update_s=dt,
                       updates_s=n*dt, wall_s=1+n*dt, warm_tokens_s=2048/dt)
            rows.append(dict(engine=e, result=run, source_sha256="example", length=2048, steps=n,
                             validation_size=0, dataset="random", batch=1, warmup=4,
                             checkpoint_blocks=True, optimizer="AdamW"))
    return rows


class RotationTests(unittest.TestCase):
    def test_gate_pair_workload(self):
        base = examples()[0]
        base.update(no_tune=True, requested_backend="native")
        base["result"].update(plans=0, attention={"selected": "native"})
        fused = copy.deepcopy(base)
        fused["experimental_gate"] = 64
        fused["result"]["losses"][2] = 1.25
        self.assertEqual(gate_pairs([fused, base])["pairs"][0]["max_training_loss_gap"], .25)
        for runs in ([base], [base, base], [base, dict(fused, experimental_gate=192), base, fused],
                     [base, dict(fused, source_sha256="different")], [base, dict(fused, no_tune=False)]):
            with self.assertRaises(ValueError):
                gate_pairs(runs)

    def test_tied_rates_have_no_winner(self):
        rows = examples()
        for row in rows:
            if row["engine"] == "torch":
                for key in ("seconds", "labelled_tokens_s", "first_update_s", "updates_s", "warm_tokens_s", "wall_s"):
                    row["result"][key] = rows[0]["result"][key]
        self.assertIsNone(rotated(rows)["warm_ranking"])

    def test_order_and_spread(self):
        rows = examples()
        report = rotated(reversed(rows))
        self.assertEqual(report["warm_ranking"], ["swage", "torch", "unsloth"])
        self.assertEqual(report["spread"]["swage"]["warm_tokens_s"]["mad"], 0)
        # A reversal in one round prevents a ranking.
        a, b = rows[3]["result"], rows[5]["result"]
        for field in ("seconds", "labelled_tokens_s", "first_update_s", "updates_s", "warm_tokens_s", "wall_s"):
            a[field], b[field] = b[field], a[field]
        self.assertIsNone(rotated(rows)["warm_ranking"])

    def test_reject_partial_and_mismatched_rotations(self):
        source = examples()
        with self.assertRaises(ValueError):
            rotated(source[:-1])
        for key, value in (("round", 1), ("slot", 1), ("initial_sha256", "wrong"), ("labelled_tokens", 1),
                           ("checkpointing", False), ("batches_sha256", "wrong"), ("error", "OOM")):
            rows = copy.deepcopy(source)
            rows[-1]["result"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                rotated(rows)
        for key in ("source_sha256", "optimizer"):
            rows = copy.deepcopy(source)
            for row in rows[-3:]:
                row[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                rotated(rows)
        rows = copy.deepcopy(source)
        for i, row in enumerate(rows):
            row["engine"] = source[i%3]["engine"]
            row["result"]["torch_imported"] = row["engine"] != "swage"
        with self.assertRaisesRegex(ValueError, "all three slots"):
            rotated(rows)
