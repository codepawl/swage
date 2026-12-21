"""Verify selective/partial block checkpointing across planner, CUDA kernels, and CLI."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from decoder import Decoder, read_config
from memory_plan import auto_fit, plan
from test_lora_targets import make_tiny_dataset
from train_lm import fit, parser

QWEN_7B_CONFIG = dict(
    model_type="qwen2", tie_word_embeddings=False, hidden_act="silu",
    hidden_size=3584, num_attention_heads=28, num_key_value_heads=4,
    intermediate_size=18944, num_hidden_layers=28, vocab_size=152064,
    rms_norm_eps=1e-6, max_position_embeddings=32768,
)

TINY_LLAMA_4L = dict(
    model_type="llama", tie_word_embeddings=True, hidden_act="silu",
    hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=256, num_hidden_layers=4, vocab_size=64,
    rms_norm_eps=1e-5, max_position_embeddings=64,
)

TINY_QWEN2_4L = dict(
    model_type="qwen2", tie_word_embeddings=False, hidden_act="silu",
    hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=256, num_hidden_layers=4, vocab_size=64,
    rms_norm_eps=1e-6, max_position_embeddings=64,
)

TINY_QWEN3_4L = dict(
    model_type="qwen3", tie_word_embeddings=True, hidden_act="silu",
    hidden_size=256, head_dim=128, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=384, num_hidden_layers=4, vocab_size=64,
    rms_norm_eps=1e-6, max_position_embeddings=64, rope_theta=1000000.0,
)


class SelectiveCheckpointConfigTests(unittest.TestCase):
    def test_planner_kept_activations_and_checkpoints_scale_linearly(self):
        full = plan(QWEN_7B_CONFIG, 1, 4096, 4, targets="all")
        half = plan(QWEN_7B_CONFIG, 1, 4096, 4, targets="all", checkpoint_layers=14)
        none = plan(QWEN_7B_CONFIG, 1, 4096, 4, targets="all", checkpoint_layers=0)
        self.assertNotIn("kept_activations", full["components_bytes"])
        self.assertEqual(full["components_bytes"]["checkpoints"], 2 * half["components_bytes"]["checkpoints"])
        self.assertEqual(none["components_bytes"]["checkpoints"], 0)
        self.assertEqual(
            none["components_bytes"]["kept_activations"],
            2 * half["components_bytes"]["kept_activations"],
        )
        self.assertGreater(none["estimated_bytes"], half["estimated_bytes"])
        self.assertGreater(half["estimated_bytes"], full["estimated_bytes"])

    def test_auto_fit_prefers_fewer_checkpoint_layers_when_vram_allows(self):
        roomy = auto_fit(QWEN_7B_CONFIG, 1, 4096, 4, targets="all", vram_bytes=24 * 10**9, ram_bytes=32 * 10**9)
        self.assertTrue(roomy["fits"])
        self.assertFalse(roomy["recommended"]["host_checkpoints"])
        self.assertEqual(roomy["recommended"]["host_layers"], 0)
        self.assertLess(roomy["recommended"]["checkpoint_layers"], 28)
        self.assertEqual(roomy["recommended"]["kept_layers"], 28 - roomy["recommended"]["checkpoint_layers"])
        self.assertLessEqual(roomy["budget_bytes"], 24 * 10**9)

        mid_4k = auto_fit(QWEN_7B_CONFIG, 1, 4096, 4, targets="all", vram_bytes=12 * 10**9, ram_bytes=32 * 10**9)
        self.assertTrue(mid_4k["fits"])
        self.assertTrue(mid_4k["recommended"]["host_embeddings"])
        self.assertEqual(mid_4k["recommended"]["kept_layers"], 6)
        self.assertEqual(mid_4k["recommended"]["checkpoint_layers"], 22)

        mid_8k = auto_fit(QWEN_7B_CONFIG, 1, 8192, 4, targets="all", vram_bytes=12 * 10**9, ram_bytes=32 * 10**9)
        self.assertTrue(mid_8k["fits"])
        self.assertFalse(mid_8k["recommended"]["host_embeddings"])
        self.assertEqual(mid_8k["recommended"]["kept_layers"], 1)
        self.assertEqual(mid_8k["recommended"]["kept_layers"], 28 - mid_8k["recommended"]["checkpoint_layers"])

        roomy_qv = auto_fit(QWEN_7B_CONFIG, 1, 4096, 4, targets="qv", vram_bytes=24 * 10**9, ram_bytes=32 * 10**9)
        self.assertTrue(roomy_qv["fits"])
        self.assertFalse(roomy_qv["recommended"]["host_embeddings"])
        self.assertEqual(roomy_qv["recommended"]["checkpoint_layers"], 0)
        self.assertEqual(roomy_qv["recommended"]["kept_layers"], 28)

        tight = auto_fit(QWEN_7B_CONFIG, 1, 8192, 4, targets="all", vram_bytes=6 * 10**9, ram_bytes=4 * 10**9)
        self.assertTrue(tight["fits"])
        self.assertTrue(tight["recommended"]["host_checkpoints"])
        self.assertEqual(tight["recommended"]["checkpoint_layers"], 28)
        self.assertEqual(tight["recommended"]["kept_layers"], 0)

    def test_invalid_checkpoint_layers_rejected(self):
        for bad in (-1, 29, True):
            with self.assertRaisesRegex(ValueError, "checkpoint layers"):
                plan(QWEN_7B_CONFIG, 1, 4096, 4, checkpoint_layers=bad)
        with self.assertRaisesRegex(ValueError, "Host checkpoints"):
            plan(QWEN_7B_CONFIG, 1, 4096, 4, host_checkpoints=True, checkpoint_layers=14)
        with self.assertRaisesRegex(ValueError, "Host layers"):
            plan(QWEN_7B_CONFIG, 1, 4096, 4, host_layers=4, checkpoint_layers=14)


class SelectiveCheckpointGpuTests(unittest.TestCase):
    def _assert_selective_parity(self, config, *, nf4, targets, packed=False, graph=False):
        tokens = np.arange(32, dtype=np.int32).reshape(1, 32) % config["vocab_size"]
        labels = np.roll(tokens, -1, axis=1)
        labels[0, -1] = -100
        positions = np.array([[i % 16 for i in range(32)]], dtype=np.int32)
        documents = np.array([[i // 16 for i in range(32)]], dtype=np.int32)

        def run_variant(ckpt_layers):
            storage = "bf16" if ckpt_layers > 0 else "gpu"
            with Decoder(
                config, 1, 32, rank=4, targets=targets, seed=17,
                bf16=True, flash=True, nf4=nf4, backend="native",
                checkpoint_blocks=ckpt_layers > 0, checkpoint_layers=ckpt_layers,
                activation_storage=storage, packed=packed, graph=graph,
            ) as model:
                if packed:
                    loss = model.run(tokens, labels, positions=positions, documents=documents)
                else:
                    loss = model.run(tokens, labels)
                weights = {name: model.read(name) for name in model.names}
                return loss, weights, model.buffer_bytes

        ref_loss, ref_weights, ref_bytes = run_variant(4)
        for ckpt_layers in (3, 2, 1, 0):
            with self.subTest(model=config["model_type"], nf4=nf4, packed=packed, graph=graph, ckpt=ckpt_layers):
                loss, weights, buf_bytes = run_variant(ckpt_layers)
                self.assertAlmostEqual(loss, ref_loss, delta=2e-3)
                for name in ref_weights:
                    np.testing.assert_allclose(weights[name], ref_weights[name], rtol=2e-3, atol=2e-3)
                self.assertLess(buf_bytes["boundaries"], ref_bytes["boundaries"] if ckpt_layers == 3 else prev_boundaries)
                prev_boundaries = buf_bytes["boundaries"]

    def test_parity_llama_qwen2_qwen3_graph_and_packed(self):
        self._assert_selective_parity(TINY_LLAMA_4L, nf4=True, targets="all", packed=False, graph=False)
        self._assert_selective_parity(TINY_LLAMA_4L, nf4=True, targets="all", packed=True, graph=True)
        self._assert_selective_parity(TINY_QWEN2_4L, nf4=False, targets="qv", packed=False, graph=True)
        self._assert_selective_parity(TINY_QWEN3_4L, nf4=True, targets="all", packed=False, graph=False)

    def test_values_buffer_grows_when_fewer_layers_checkpointed(self):
        medium = dict(
            model_type="llama", tie_word_embeddings=True, hidden_act="silu",
            hidden_size=512, num_attention_heads=8, num_key_value_heads=4,
            intermediate_size=1024, num_hidden_layers=4, vocab_size=128,
            rms_norm_eps=1e-5, max_position_embeddings=256,
        )
        values_by_ckpt = {}
        for ckpt_layers in (4, 2, 0):
            with Decoder(
                medium, 1, 256, rank=4, targets="all", seed=7,
                bf16=True, flash=True, nf4=True, backend="native",
                checkpoint_blocks=ckpt_layers > 0, checkpoint_layers=ckpt_layers,
                activation_storage="bf16" if ckpt_layers > 0 else "gpu", graph=False,
            ) as model:
                values_by_ckpt[ckpt_layers] = model.buffer_bytes["values"]
        self.assertLess(values_by_ckpt[4], values_by_ckpt[2])
        self.assertLess(values_by_ckpt[2], values_by_ckpt[0])

    def test_cli_selective_checkpoint_stop_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_tiny_dataset(root)
            lines = train_path.read_text(encoding="utf8").strip().splitlines()
            train_path.write_text("\n".join(lines * 2) + "\n", encoding="utf8")
            run_dir = Path(root) / "run-selective"
            base_args = [
                str(base_dir), str(train_path), str(valid_path), str(run_dir),
                "--nf4", "--rank", "4", "--targets", "all", "--length", "16", "--batch", "1",
                "--lr", "0.005", "--backend", "native", "--activation-storage", "bf16",
                "--checkpoint-layers", "1", "--no-kernel-cache", "--epochs", "1", "--checkpoint-every", "1",
            ]
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(base_args + ["--stop-after", "1"]))
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(base_args + ["--resume"]))
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual(metrics[0]["checkpoint_layers"], 1)
            self.assertTrue((run_dir / "best" / "adapter_model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
