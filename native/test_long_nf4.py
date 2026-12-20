"""Check the training cursor, held-out assignment and resume identity on CPU."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.numpy import save_file

from long_nf4 import LENGTH, batch, resume
from prepare_wiki import streams
from report_long_nf4 import original_recipe, summarize


class LongTests(unittest.TestCase):
    def test_shift_covers_each_target_once(self):
        values = np.arange(2*LENGTH+1)
        first, second = (batch(values, i) for i in range(2))
        self.assertEqual(first[1][0, -1], second[0][0, 0])
        np.testing.assert_array_equal(np.concatenate([first[1][0], second[1][0]]), values[1:])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            batch(values, 2)

    def test_splits_deduplicate_ids_and_text_before_packing(self):
        class Numbers:
            @staticmethod
            def encode(text, add_special_tokens):
                return SimpleNamespace(ids=[int(text)])

        rows = [(i, str(i)) for i in range(1, 2000)]
        sizes = dict(train=48, valid=12, test=16)
        reference, counts = streams(rows, Numbers(), 0, sizes)
        extra = [(1, "1"), (1, "6000"), (5000, "   1 ")] + rows
        result, actual = streams(extra, Numbers(), 0, sizes)
        self.assertEqual(counts, actual)
        seen = set()
        for key, tokens in result.items():
            np.testing.assert_array_equal(tokens, reference[key])
            self.assertEqual(len(tokens), sizes[key]+1)
            self.assertFalse(seen.intersection(tokens[::2]))
            seen.update(tokens[::2])

    def test_resume_rejects_wrong_experiment_or_cursor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"last.safetensors"
            self.assertEqual(resume(path, "abc"), (0, []))
            for step in ("1", "2"):
                save_file({"m": np.zeros(2)}, path, metadata=dict(signature="abc", step=step, history="[{}]"))
                with self.assertRaisesRegex(ValueError, "different"):
                    resume(path, "other")
                if step == "1":
                    self.assertEqual(resume(path, "abc"), (1, [{}]))
                else:
                    with self.assertRaisesRegex(ValueError, "history"):
                        resume(path, "abc")

    def test_published_digest_has_one_unambiguous_source(self):
        corpus = dict(text_encoder_file_sha256="digest")
        self.assertEqual(original_recipe(dict(corpus=corpus)), dict(corpus=dict(tokenizer_sha256="digest")))
        corpus["tokenizer_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            original_recipe(dict(corpus=corpus))

    def test_summary_requires_complete_trajectory_and_blind_test(self):
        targets = dict(train=4, valid=2, test=2)
        recipe = dict(corpus=dict(targets=targets), length=2)
        signature = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        score = dict(block_losses=[0.], loss=0., perplexity=1.)
        common = dict(signature=signature, recipe=recipe, gpu="gpu", torch_imported=False,
                      exit_code=0, labelled_tokens=2, losses=[1.], seconds=[2.], updates_s=2.,
                      dedicated_peak_bytes=8, shared_peak_bytes=3, host_peak_working_set_bytes=2, wall_s=4.)
        first = dict(common, start_step=0, step=1, validation=[
            dict(step=0, valid=score, test=score), dict(step=1, valid=score)])
        last = dict(common, start_step=1, step=2, validation=[dict(step=2, valid=score, test=score)])
        self.assertEqual(summarize([last, first])["update_tokens_s"], 1.)
        with self.assertRaisesRegex(ValueError, "unfinished"):
            summarize([first])
        with self.assertRaisesRegex(ValueError, "repeated"):
            summarize([first, first, last])
        with self.assertRaisesRegex(ValueError, "identity"):
            summarize([first, dict(last, signature="changed")])
        first["validation"][1]["test"] = score
        with self.assertRaisesRegex(ValueError, "Unexpected test"):
            summarize([first, last])
