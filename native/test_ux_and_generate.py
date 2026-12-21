"""Verify auto --fit memory planning, unified flags, and native CUDA generation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from decoder import Decoder, gpu_memory_bytes, read_config
from generate import generate_text, load_adapter_metadata, sample_next_token
from memory_plan import auto_fit, plan, reconcile_gpu_memory
from test_lora_targets import FLASH_CONFIG, make_tiny_dataset
from train_lm import fit, parser

QWEN_7B_CONFIG = dict(
    model_type="qwen2", tie_word_embeddings=False, hidden_act="silu",
    hidden_size=3584, num_attention_heads=28, num_key_value_heads=4,
    intermediate_size=18944, num_hidden_layers=28, vocab_size=152064,
    rms_norm_eps=1e-6, max_position_embeddings=32768,
)

TIED_3B_CONFIG = dict(
    model_type="llama", tie_word_embeddings=True, hidden_act="silu",
    hidden_size=2048, num_attention_heads=16, num_key_value_heads=4,
    intermediate_size=8192, num_hidden_layers=28, vocab_size=32000,
    rms_norm_eps=1e-5, max_position_embeddings=8192,
)


class AutoFitTests(unittest.TestCase):
    def test_total_host_bytes_accounts_for_resident_and_streamed_embeddings(self):
        resident = plan(QWEN_7B_CONFIG, 1, 4096, 4, host_embeddings=True)
        streamed = plan(QWEN_7B_CONFIG, 1, 4096, 4, stream_embeddings=True)
        expected_table = 2 * QWEN_7B_CONFIG["vocab_size"] * QWEN_7B_CONFIG["hidden_size"]
        self.assertEqual(resident["total_host_bytes"] - streamed["total_host_bytes"], expected_table)
        self.assertEqual(streamed["total_host_bytes"], streamed["pinned_host_bytes"])

    def test_auto_fit_ladder_for_7b_and_tied_models(self):
        roomy = auto_fit(QWEN_7B_CONFIG, 1, 4096, 4, vram_bytes=24 * 10**9, ram_bytes=32 * 10**9)
        self.assertTrue(roomy["fits"])
        self.assertFalse(roomy["recommended"]["host_embeddings"])
        self.assertEqual(roomy["recommended"]["host_layers"], 0)
        mid = auto_fit(QWEN_7B_CONFIG, 1, 4096, 4, vram_bytes=7 * 10**9, ram_bytes=16 * 10**9)
        self.assertTrue(mid["fits"])
        self.assertTrue(mid["recommended"]["host_embeddings"])
        self.assertLessEqual(mid["budget_bytes"], 7 * 10**9)
        tight = auto_fit(QWEN_7B_CONFIG, 1, 8192, 4, vram_bytes=6 * 10**9, ram_bytes=4 * 10**9)
        self.assertTrue(tight["fits"])
        self.assertTrue(tight["recommended"]["stream_embeddings"])
        self.assertTrue(tight["recommended"]["host_checkpoints"])
        self.assertGreater(tight["recommended"]["host_layers"], 0)
        self.assertLessEqual(tight["budget_bytes"], 6 * 10**9)
        self.assertLessEqual(tight["total_host_bytes"], 4 * 10**9)
        tied = auto_fit(TIED_3B_CONFIG, 1, 4096, 4, vram_bytes=5 * 10**9, ram_bytes=16 * 10**9)
        self.assertTrue(tied["fits"])
        self.assertFalse(tied["recommended"]["host_embeddings"])
        impossible = auto_fit(QWEN_7B_CONFIG, 1, 8192, 4, vram_bytes=2 * 10**9, ram_bytes=16 * 10**9)
        self.assertFalse(impossible["fits"])
        self.assertIn("VRAM", impossible["advice"])

    def test_sample_next_token_modes(self):
        logits = np.array([1.0, 5.0, 2.0, -3.0], dtype=np.float32)
        self.assertEqual(sample_next_token(logits, temperature=0.0), 1)
        generator = np.random.default_rng(123)
        draws = {sample_next_token(logits, temperature=1.0, top_k=1, rng=generator) for _ in range(10)}
        self.assertEqual(draws, {1})
        draws_p = {sample_next_token(logits, temperature=0.8, top_k=4, top_p=0.5, rng=generator) for _ in range(20)}
        self.assertEqual(draws_p, {1})
        with self.assertRaises(ValueError):
            sample_next_token(logits, temperature=-1.0)
        with self.assertRaises(ValueError):
            sample_next_token(logits, top_p=0.0)

    def test_reconcile_gpu_memory_handles_wddm_linux_and_mismatches(self):
        mib = 2**20
        total = 12288 * mib
        self.assertEqual(
            reconcile_gpu_memory((11248 * mib, total), (10500 * mib, total)),
            (10500 * mib, total),
        )
        self.assertEqual(
            reconcile_gpu_memory((9000 * mib, total), (10500 * mib, total)),
            (9000 * mib, total),
        )
        self.assertEqual(
            reconcile_gpu_memory((11248 * mib, total), (20000 * mib, 24576 * mib)),
            (11248 * mib, total),
        )
        self.assertEqual(
            reconcile_gpu_memory((11248 * mib, total), None),
            (11248 * mib, total),
        )
        self.assertEqual(
            reconcile_gpu_memory(None, (10500 * mib, total)),
            (10500 * mib, total),
        )
        self.assertIsNone(reconcile_gpu_memory(None, None))

    def test_load_adapter_metadata_resolves_best_subdir(self):
        with tempfile.TemporaryDirectory() as root:
            best = Path(root) / "best"
            best.mkdir()
            (best / "adapter_model.safetensors").write_bytes(b"stub")
            (best / "adapter_config.json").write_text(
                json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}),
                encoding="utf8",
            )
            weights, rank, alpha, targets = load_adapter_metadata(root)
            self.assertEqual(weights, best / "adapter_model.safetensors")
            self.assertEqual(rank, 16)
            self.assertEqual(alpha, 32)
            self.assertEqual(targets, ["q_proj", "v_proj"])
        with tempfile.TemporaryDirectory() as missing:
            with self.assertRaises(FileNotFoundError) as ctx:
                load_adapter_metadata(missing)
            self.assertIn("best", str(ctx.exception))


class GenerateAndFitGpuTests(unittest.TestCase):
    def test_gpu_memory_reports_positive_values(self):
        memory = gpu_memory_bytes()
        self.assertIsNotNone(memory)
        free_bytes, total_bytes = memory
        self.assertGreater(free_bytes, 0)
        self.assertGreaterEqual(total_bytes, free_bytes)

    def test_logits_at_matches_last_logits_and_prefix_invariance(self):
        tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]], dtype=np.int32)
        targets = np.full_like(tokens, -100)
        targets[0, 0] = 2
        with tempfile.TemporaryDirectory() as root:
            base_dir = Path(root) / "base"
            untied = dict(FLASH_CONFIG, tie_word_embeddings=False)
            with Decoder(untied, 1, 16, seed=13) as base_model:
                base_model.export(base_dir, untied, "tiny-gen")
            config = read_config(base_dir)
            for options in (
                dict(rank=0, bf16=False, flash=False, nf4=False),
                dict(rank=4, targets="all", bf16=True, flash=True, nf4=False, checkpoint_blocks=True, backend="native"),
                dict(rank=4, targets="all", bf16=True, flash=True, nf4=True, checkpoint_blocks=True,
                     host_embeddings=True, backend="native"),
            ):
                with self.subTest(options=options):
                    with Decoder(config, 1, 16, base=base_dir, graph=False, **options) as model:
                        _, expected = model.run(tokens, targets, train=False, last_logits=True)
                        actual = model.logits_at(tokens, 15)
                        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
                        prefix = tokens.copy()
                        prefix[0, 6:] = 0
                        first = model.logits_at(prefix, 5)
                        changed = prefix.copy()
                        changed[0, 6:] = 23
                        second = model.logits_at(changed, 5)
                        np.testing.assert_allclose(first, second, rtol=1e-5, atol=1e-5)

    def test_fit_training_and_native_generate(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_tiny_dataset(root)
            run_dir = Path(root) / "run-fit"
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args([
                    str(base_dir), str(train_path), str(valid_path), str(run_dir),
                    "--fit", "--vram-gb", "6", "--rank", "4", "--alpha", "8", "--targets", "all",
                    "--host-checkpoints", "--length", "16", "--batch", "1", "--lr", "0.005",
                    "--backend", "native", "--no-kernel-cache", "--epochs", "2",
                ]))
            adapter_dir = run_dir / "best"
            self.assertTrue((adapter_dir / "adapter_model.safetensors").is_file())
            base_output = generate_text(
                base_dir, "w1 w2 w3", max_new_tokens=6, length=16, temperature=0.0,
                fit=True, vram_gb=6, backend="native", stop_on_eos=False,
            )
            tuned_first = generate_text(
                base_dir, "w1 w2 w3", adapter=adapter_dir, max_new_tokens=6, length=16,
                temperature=0.0, fit=True, vram_gb=6, backend="native", stop_on_eos=False,
            )
            tuned_second = generate_text(
                base_dir, "w1 w2 w3", adapter=adapter_dir, max_new_tokens=6, length=16,
                temperature=0.0, fit=True, vram_gb=6, backend="native", stop_on_eos=False,
            )
            self.assertFalse(base_output["torch_imported"])
            self.assertFalse(tuned_first["torch_imported"])
            self.assertEqual(tuned_first["generated_tokens"], 6)
            self.assertEqual(tuned_first["completion"], tuned_second["completion"])
            self.assertTrue("torch" not in sys.modules)


if __name__ == "__main__":
    unittest.main()
