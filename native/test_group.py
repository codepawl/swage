"""Token-weighted AdamW, clipping, scheduling and within-epoch checkpoints."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from decoder import Decoder
from train_lm import fit, parser, rate_at


CONFIG = dict(model_type="llama", tie_word_embeddings=True, hidden_act="silu", hidden_size=16,
              num_attention_heads=4, num_key_value_heads=2, intermediate_size=25, num_hidden_layers=2,
              vocab_size=37, rms_norm_eps=1.e-5, max_position_embeddings=32, initializer_range=.05, eos_token_id=0)


class GroupTests(unittest.TestCase):
    def test_uneven_supervision_matches_combined_batch(self):
        tokens = np.arange(16).reshape(2, 8)
        labels = tokens + 1
        labels[0, :-1] = -100
        batches = list(zip(np.split(tokens, 2), np.split(labels, 2)))
        for graph in (False, True):
            for rank in (0, 2):
                with (Decoder(CONFIG, 2, 8, rank=rank, graph=graph) as reference,
                      Decoder(CONFIG, 1, 8, rank=rank, graph=graph) as grouped):
                    for step in range(3):
                        loss = reference.run(tokens, labels)
                        self.assertAlmostEqual(grouped.update(batches), loss, delta=2.e-5)
                        self.assertEqual(grouped.step, step+1)
                        for key in (*grouped.names, -1, -2):
                            np.testing.assert_allclose(grouped.read(key), reference.read(key), atol=2.e-5, rtol=2.e-4)

    def test_clip_after_accumulation_and_reject_invalid_input(self):
        tokens = np.arange(8).reshape(1, 8)
        sample = tokens, tokens + 1
        with Decoder(CONFIG, 1, 8) as model:
            for invalid in ([], [sample, (tokens, tokens + 100)]):
                with self.assertRaises(ValueError):
                    model.update(invalid)
            self.assertEqual(model.step, 0)
            model.update([sample, sample], max_grad_norm=.01)
            self.assertGreater(model.last_grad_norm, .01)
            self.assertAlmostEqual(np.linalg.norm(model.read(-1)), .001, delta=1.e-6)
            self.assertEqual(model.step, 1)
            model.run(*sample)
            model.update([sample], lr=1.e-6)
            self.assertEqual(model.step, 3)

    def test_schedule_has_fixed_optimizer_steps(self):
        args = parser().parse_args(["base", "train", "valid", "out", "--lr", "1",
                                    "--warmup-steps", "2", "--decay-steps", "3"])
        np.testing.assert_allclose([rate_at(args, step) for step in range(1, 7)], [.5, 1., .7, .4, .1, .1])

    def test_mid_epoch_nf4_resume_and_partial_group(self):
        config = dict(CONFIG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1, intermediate_size=192)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            base = root/"base"
            with Decoder(config, 1, 8) as model:
                model.export(base, config, "tiny")
            tokenizer = Tokenizer(WordLevel({"eos": 0, "a": 1, "b": 2}))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer.save(str(base/"tokenizer.json"))
            dataset = root/"samples.jsonl"
            dataset.write_text("".join(json.dumps({"text": "a b "*count})+"\n" for count in (1, 2, 3, 1, 2)))

            def train(label, *flags):
                args = [str(base), str(dataset), str(dataset), str(root/label), "--epochs", "2", "--length", "8",
                        "--rank", "4", "--nf4", "--backend", "native", "--nf4-cache", str(root/"packed"),
                        "--no-kernel-cache", "--accumulate-steps", "2", "--warmup-steps", "2", "--decay-steps", "5",
                        "--max-grad-norm", ".01", "--checkpoint-every", "2"]
                fit(parser().parse_args(args + list(flags)))

            train("full")
            train("resumed", "--stop-after", "2")
            with safe_open(root/"resumed/last.safetensors", framework="numpy") as saved:
                self.assertEqual(json.loads(saved.metadata()["progress"])["position"], 4)
                self.assertEqual(saved.metadata()["step"], "2")
            with self.assertRaisesRegex(ValueError, "settings changed"):
                train("resumed", "--resume", "--accumulate-steps", "3")
            train("resumed", "--resume")
            for name in ("last.safetensors", "best/adapter_model.safetensors"):
                with (safe_open(root/"full"/name, framework="numpy") as expected,
                      safe_open(root/"resumed"/name, framework="numpy") as actual):
                    if name.startswith("last"):
                        self.assertEqual(actual.metadata()["step"], "6")
                        for key in ("step", "train_loss", "valid_loss", "lr"):
                            self.assertEqual([row[key] for row in json.loads(expected.metadata()["history"])],
                                             [row[key] for row in json.loads(actual.metadata()["history"])])
                    self.assertEqual(expected.keys(), actual.keys())
                    for key in expected.keys():
                        np.testing.assert_array_equal(actual.get_tensor(key), expected.get_tensor(key))
