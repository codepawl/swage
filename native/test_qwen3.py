"""Tied heads, Qwen3 replay, VRAM estimates and held-out checkpoint selection."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from compare_nf4 import Selection
from decoder import Decoder, shape
from memory_plan import plan


CONFIG = dict(model_type="qwen3", hidden_act="silu", hidden_size=128, head_dim=64,
              num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
              tie_word_embeddings=True, intermediate_size=192, vocab_size=37,
              rms_norm_eps=1e-6, max_position_embeddings=64, rope_theta=1000000.)


class QwenTests(unittest.TestCase):
    def test_duplicate_tied_head_must_match(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base/"config.json").write_text(json.dumps(CONFIG))
            with Decoder(CONFIG, 1, 8) as model:
                weights = {key: model.read(key) for key in model.names}
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"].copy()
            save_file(weights, base/"model.safetensors")
            with Decoder(CONFIG, 1, 8, base=base) as model:
                np.testing.assert_array_equal(model.read("model.embed_tokens.weight"), weights["lm_head.weight"])
            weights["lm_head.weight"][0, 0] += 1
            save_file(weights, base/"model.safetensors")
            with self.assertRaisesRegex(ValueError, "Tied output head"):
                Decoder(CONFIG, 1, 8, base=base)

    def test_qwen3_replay(self):
        tokens = np.arange(16).reshape(1, 16)
        options = dict(rank=4, nf4=True, flash=True, bf16=True, backend="native")
        with (Decoder(CONFIG, 1, 16, graph=False, **options) as reference,
              Decoder(CONFIG, 1, 16, checkpoint_blocks=True, **options) as replay):
            estimate = plan(CONFIG, 1, 16, 4)
            self.assertEqual(estimate["trainable"], reference.count)
            for _ in range(3):
                loss = reference.run(tokens, tokens+1)
                self.assertAlmostEqual(loss, replay.run(tokens, tokens+1), delta=1e-5)
                np.testing.assert_allclose(reference.read(-1), replay.read(-1), atol=2e-5, rtol=2e-4)

    def test_head_geometry(self):
        with self.assertRaises(ValueError):
            shape(dict(CONFIG, head_dim=128), 1, 4, 4)
        with self.assertRaises(ValueError):
            plan(CONFIG, 1, 4, 4, host_embeddings=True)

    def test_qwen2_7b_nf4_plan(self):
        config = dict(CONFIG, model_type="qwen2", hidden_size=3584, num_attention_heads=28,
                   num_key_value_heads=4, intermediate_size=18944, num_hidden_layers=28,
                   head_dim=128, vocab_size=152064, tie_word_embeddings=False)
        budget = plan(config, 4, 48, 4)
        self.assertEqual(budget["cache_file_bytes"], 28*3584*(2*3584+2*512+3*18944)*34//64+80)
        self.assertEqual(budget["components_bytes"]["output"], 4*152064+2*192*3584)
        config["max_position_embeddings"] = 4096
        offload = plan(config, 1, 4096, 4, host_checkpoints=True)
        self.assertEqual(offload["components_bytes"]["checkpoints"], 2*4096*3584*2)
        self.assertEqual(offload["pinned_host_bytes"], 27*4096*3584*2)

        streamed = plan(config, 1, 4096, 4, host_checkpoints=True, async_checkpoints=True, host_layers=6)
        code_bytes = 3584*(2*3584+2*512+3*18944)//2
        self.assertEqual(streamed["pinned_checkpoint_bytes"], 26*4096*3584*2)
        self.assertEqual(streamed["pinned_code_bytes"], 6*code_bytes)
        self.assertEqual(streamed["pinned_host_bytes"], 26*4096*3584*2 + 6*code_bytes)
        self.assertEqual(offload["estimated_bytes"] - streamed["estimated_bytes"], 4*code_bytes)
        self.assertEqual(offload["cache_file_bytes"], streamed["cache_file_bytes"])
        with self.assertRaisesRegex(ValueError, "host layers"):
            plan(config, 1, 4096, 4, host_layers=29)
        with self.assertRaisesRegex(ValueError, "host-checkpoints"):
            plan(config, 1, 4096, 4, async_checkpoints=True)

    def test_memory_budget(self):
        config = dict(CONFIG, tie_word_embeddings=False)
        direct = plan(config, 1, 16, 4)
        host = plan(config, 1, 16, 4, host_embeddings=True)
        self.assertEqual(direct["budget_bytes"] - host["budget_bytes"], 2*(37+16)*128)
        streamed = plan(config, 1, 16, 4, stream_embeddings=True)
        self.assertEqual(streamed["host_embedding_bytes"], 2*16*128)
        self.assertEqual(streamed["embedding_file_bytes"], 2*37*128)
        self.assertEqual(streamed["budget_bytes"], host["budget_bytes"])
        self.assertEqual(host["host_embedding_bytes"], 2*(37+16)*128)
        self.assertEqual(host["pinned_host_bytes"], 2*16*128)
        large = plan(dict(config, max_position_embeddings=8192), 1, 8192, 4, host_embeddings=True)
        self.assertEqual(large["pinned_embedding_bytes"], 2*512*128)
        self.assertEqual(large["host_embedding_bytes"], 2*(37+512)*128)
        self.assertEqual(host["budget_bytes"], sum(host["components_bytes"].values()) + 512*2**20)
        grouped = plan(config, 1, 16, 4, accumulate_steps=2)
        self.assertEqual(grouped["estimated_bytes"] - direct["estimated_bytes"], 4*direct["trainable"])

    def test_selection_only_reads_test_after_training(self):
        class MockAdapter:
            names = ["adapter"]
            test = object()
            weight = 1
            evaluations = 0

            def read(self, name):
                return self.weight

            def write(self, name, value):
                self.weight = value

            def score(self, model, step, batches, torch):
                self.evaluations += 1
                return self.weight

        for metric, expected in (("loss", 2), ("macro_f1", 1)):
            model = MockAdapter()
            selection = Selection(metric, model, None)
            selection.consider(dict(step=1, loss=.5, macro_f1=.7))
            model.weight = 2
            selection.consider(dict(step=2, loss=.3, macro_f1=.7))
            self.assertEqual(model.evaluations, 0)
            self.assertEqual(selection.finish(model, 2), dict(final=2, selected=expected))
            self.assertEqual(model.evaluations, 1 if expected == 2 else 2)
