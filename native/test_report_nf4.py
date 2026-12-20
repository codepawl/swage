"""CPU checks for rotated NF4 summaries, including malformed runs."""
import copy
import unittest

from report_nf4 import diagnose, gate_pairs, packed_pairs, rotated, summarize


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


class PackedPairTests(unittest.TestCase):
    def test_real_text_requires_identical_workloads_and_holdout(self):
        native, _, reference = examples()[:3]
        native.update(host_layers=6, host_checkpoints=True, async_checkpoints=True, graph=True)
        native.update(no_tune=True, requested_backend="cudnn")
        reference.update(graph=False, no_tune=False, requested_backend="auto")
        for report in (native, reference):
            report.update(dataset="UIT-VSFC-text", heldout_tokens=8192, seed=13, adapter_seed=42)
            result = report["result"]
            tokens = report["length"] * report["steps"]
            result.update(heldout_sha256="a"*64, labelled_tokens=tokens,
                          labelled_tokens_s=tokens/result["updates_s"], dedicated_peak_bytes=6_000_000_000,
                          validation=[dict(step=0, loss=2.), dict(step=report["steps"], loss=1.)])
        summary = packed_pairs([reference, native])
        metrics = summary["pairs"][0]["metrics"]["swage"]
        self.assertTrue(metrics["below_6gib"])
        self.assertFalse(metrics["below_6gb"])
        self.assertEqual(summary["median_warm_ratio"], 4.)
        self.assertTrue(summary["engine_settings"]["swage"]["graph"])
        self.assertFalse(summary["engine_settings"]["unsloth"]["graph"])
        second = copy.deepcopy([native, reference])
        for doc in second:
            doc["seed"] += 1
        self.assertEqual(metrics["warm_step_mad_s"], 0)
        second[0]["no_tune"] = False
        with self.assertRaisesRegex(ValueError, "attention"):
            packed_pairs([native, reference, *second])
        second[0]["no_tune"] = True
        second[0]["graph"] = False
        with self.assertRaisesRegex(ValueError, "graph settings"):
            packed_pairs([native, reference, *second])
        with self.assertRaisesRegex(ValueError, "one complete pair"):
            packed_pairs([native])
        reference["result"]["heldout_sha256"] = "b"*64
        with self.assertRaisesRegex(ValueError, "heldout_sha256"):
            packed_pairs([native, reference])
        reference["result"]["heldout_sha256"] = "a"*64
        reference["result"]["validation"][-1]["loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "loss"):
            packed_pairs([native, reference])


class SelectionTests(unittest.TestCase):
    def test_test_split_must_follow_validation_winner(self):
        report = examples()[0]
        report.update(validation_size=3, test_size=3, dataset="UIT-VSFC", select_by="loss")
        row = report["result"]
        row.update(labelled_tokens=34, labelled_tokens_s=2.)
        perfect = dict(f1=[1., 1., 1.], accuracy=1., macro_f1=1.,
                       confusion=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        row["validation"] = [dict(perfect, step=step, loss=loss)
                             for step, loss in [(0, .01), (17, .2), (34, .4)]]
        row["test"] = dict(final=dict(perfect, step=34, loss=.1),
                           selected=dict(perfect, step=17, loss=.5))
        scores = summarize([report])["metrics"]["swage"]["test"]
        self.assertEqual(scores["selected"]["step"], 17)
        row["test"]["selected"] = row["test"]["final"]
        with self.assertRaisesRegex(ValueError, "validation selection"):
            summarize([report])

    def test_mixed_prompt_seeds_cannot_share_a_summary(self):
        first, second = examples()[:2]
        first["seed"], second["seed"] = 19, 20
        with self.assertRaisesRegex(ValueError, "seed"):
            summarize([first, second])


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


class DiagnosticTests(unittest.TestCase):
    def test_slow_steps_use_measured_windows(self):
        sample = examples()[0]
        row = sample["result"]
        row["seconds"][5] = 3.
        row["updates_s"] = sum(row["seconds"])
        row["labelled_tokens_s"] = row["labelled_tokens"]/row["updates_s"]
        row["wall_s"] = 30.
        row["telemetry"] = [dict(elapsed_s=t, worker_engine_pct=v) for t, v in [(4, 9), (6, 80), (9, 10)]]
        # Old capacity runs use ready time and cumulative update duration.
        old = diagnose(sample)
        self.assertTrue(old["approximate_timeline"])
        self.assertEqual(old["slow"][0]["step"], 6)
        self.assertEqual(old["slow"][0]["samples"], 2)
        row["update_start_s"] = [1+sum(row["seconds"][:i])+(2.5 if i>=5 else 0) for i in range(34)]
        result = diagnose(sample)
        self.assertFalse(result["approximate_timeline"])
        self.assertEqual(result["slow"][0]["counters"]["worker_engine_pct"]["median"], 80)
        row["update_start_s"][6] = 7
        with self.assertRaisesRegex(ValueError, "timeline"):
            diagnose(sample)

    def test_overlap_with_steady_timings_and_missing_counters(self):
        sample = examples()[0]
        row = sample["result"]
        row["telemetry"] = [dict(elapsed_s=t, other_engine_pct=percent) for t, percent in
                            [(1, 30), (1.3, 50), (1.5, 90), (3.5, 24), (3.7, None), (3.8, 26)]]
        result = diagnose(sample)
        self.assertEqual(result["slow"], [])
        self.assertEqual([r["step"] for r in result["overlap"]], [1, 6])
        self.assertTrue(result["overlap"][0]["warmup"])
        self.assertIsNone(result["overlap"][1]["worker_median_pct"])

    def test_do_not_flag_warmup_or_steady_steps(self):
        self.assertEqual(diagnose(examples()[0])["slow"], [])
