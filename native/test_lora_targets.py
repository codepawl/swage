"""Verify configurable LoRA targets and alpha across FP32, BF16 Flash, and NF4."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from decoder import (DEFAULT_LORA_TARGETS, LORA_TARGETS, Decoder, read_config,
                     resolve_lora_alpha, resolve_lora_targets)
from memory_plan import plan
from train_lm import fit, parser

TINY_CONFIG = dict(
    model_type="llama", tie_word_embeddings=True, hidden_act="silu",
    hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
    intermediate_size=24, num_hidden_layers=2, vocab_size=37, rms_norm_eps=1e-5,
    max_position_embeddings=32, rope_theta=10000., initializer_range=0.12, eos_token_id=0,
)

FLASH_CONFIG = dict(
    model_type="llama", tie_word_embeddings=True, hidden_act="silu",
    hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=256, num_hidden_layers=3, vocab_size=64, rms_norm_eps=1e-5,
    max_position_embeddings=64, rope_theta=10000., initializer_range=0.04, eos_token_id=0,
)


def make_tiny_dataset(root):
    base_dir = Path(root) / "base"
    base_dir.mkdir()
    vocab = {f"w{index}": index for index in range(FLASH_CONFIG["vocab_size"])}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="w0"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(base_dir / "tokenizer.json"))
    with Decoder(FLASH_CONFIG, 1, 16, seed=7) as base_model:
        base_model.export(base_dir, FLASH_CONFIG, "tiny-flash")
    train_path = Path(root) / "train.jsonl"
    valid_path = Path(root) / "valid.jsonl"
    rows = [json.dumps({"text": " ".join(f"w{(offset + j) % 60 + 1}" for j in range(12))})
            for offset in range(6)]
    train_path.write_text("\n".join(rows[:4]) + "\n", encoding="utf8")
    valid_path.write_text("\n".join(rows[4:]) + "\n", encoding="utf8")
    return base_dir, train_path, valid_path


def seed_nonzero_b(model, seed=11):
    rng = np.random.default_rng(seed)
    for name in model.names:
        if ".lora_B." in name:
            tensor = model.read(name)
            model.write(name, rng.standard_normal(tensor.shape, dtype=np.float32) * np.float32(0.05))


class TargetConfigTests(unittest.TestCase):
    def test_resolve_targets_and_alpha(self):
        self.assertEqual(resolve_lora_targets(None, 4), DEFAULT_LORA_TARGETS)
        self.assertEqual(resolve_lora_targets("qv", 4), ("q_proj", "v_proj"))
        self.assertEqual(resolve_lora_targets("attn", 4), ("q_proj", "k_proj", "v_proj", "o_proj"))
        self.assertEqual(resolve_lora_targets("mlp", 4), ("gate_proj", "up_proj", "down_proj"))
        self.assertEqual(resolve_lora_targets("all", 4), LORA_TARGETS)
        self.assertEqual(resolve_lora_targets("down_proj, q_proj, down_proj", 4), ("q_proj", "down_proj"))
        self.assertEqual(resolve_lora_targets(None, 0), ())
        self.assertEqual(resolve_lora_alpha(None, 4), 4.0)
        self.assertEqual(resolve_lora_alpha(8, 4), 8.0)
        self.assertEqual(resolve_lora_alpha(None, 0), 0.0)
        for bad in ("", "unknown_proj", "q_proj,bad", []):
            with self.assertRaises(ValueError):
                resolve_lora_targets(bad, 4)
        with self.assertRaises(ValueError):
            resolve_lora_targets("all", 0)
        for bad_alpha in (0, -2, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                resolve_lora_alpha(bad_alpha, 4)
        with self.assertRaises(ValueError):
            resolve_lora_alpha(4, 0)

    def test_memory_plan_trainable_counts(self):
        default_plan = plan(FLASH_CONFIG, 1, 16, 4)
        all_plan = plan(FLASH_CONFIG, 1, 16, 4, targets="all")
        mlp_plan = plan(FLASH_CONFIG, 1, 16, 4, targets="mlp")
        self.assertEqual(default_plan["targets"], list(DEFAULT_LORA_TARGETS))
        self.assertEqual(all_plan["targets"], list(LORA_TARGETS))
        width, kv_width, hidden, layers, rank = 128, 64, 256, 3, 4
        expected_qv = layers * rank * ((width + width) + (kv_width + width))
        expected_mlp = layers * rank * (3 * (hidden + width))
        expected_all = layers * rank * (2 * (width + width) + 2 * (kv_width + width) + 3 * (hidden + width))
        self.assertEqual(default_plan["trainable"], expected_qv)
        self.assertEqual(mlp_plan["trainable"], expected_mlp)
        self.assertEqual(all_plan["trainable"], expected_all)
        self.assertGreater(all_plan["estimated_bytes"], default_plan["estimated_bytes"])


class LoraTargetKernelTests(unittest.TestCase):
    def setUp(self):
        self.tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]], dtype=np.int32)
        self.labels = np.array([[-100, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]], dtype=np.int32)

    def test_fp32_all_targets_finite_difference(self):
        tokens = np.array([[1, 2, 1, 4, 6], [0, 2, 7, 8, 9]], dtype=np.int32)
        labels = np.array([[2, 1, 4, -100, -100], [-100, 7, 8, 9, 0]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as root:
            base_dir = Path(root) / "base"
            with Decoder(TINY_CONFIG, 2, 5, seed=3) as base_model:
                base_model.export(base_dir, TINY_CONFIG, "tiny")
            config = read_config(base_dir)
            with Decoder(config, 2, 5, base=base_dir, rank=2, alpha=8,
                         targets="all", graph=False, lr=0.001, wd=0.0) as model:
                seed_nonzero_b(model)
                state = {name: model.read(name) for name in model.names}
                model.run(tokens, labels)
                grads = model.read(-1) * 10.0
                for name, weight in state.items():
                    model.write(name, weight)
                offset = 0
                for name, weight in state.items():
                    tensor_grad = grads[offset:offset + weight.size]
                    index = int(np.argmax(np.abs(tensor_grad)))
                    offset += weight.size
                    self.assertGreater(abs(float(tensor_grad[index])), 1e-5, name)
                    perturbed = weight.copy()
                    step = 0.001
                    perturbed.flat[index] += step
                    model.write(name, perturbed)
                    high = model.run(tokens, labels, train=False)
                    perturbed.flat[index] -= 2.0 * step
                    model.write(name, perturbed)
                    low = model.run(tokens, labels, train=False)
                    model.write(name, weight)
                    numeric = (high - low) / (2.0 * step)
                    np.testing.assert_allclose(numeric, tensor_grad[index], rtol=0.02, atol=0.001, err_msg=name)

    def test_bf16_and_nf4_all_targets_parity_and_graph(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir = Path(root) / "base"
            for model_type in ("llama", "qwen3"):
                config = dict(FLASH_CONFIG, model_type=model_type)
                sub = base_dir / model_type
                with Decoder(config, 1, 16, seed=5) as base_model:
                    base_model.export(sub, config, model_type)
                saved_config = read_config(sub)
                with Decoder(saved_config, 1, 16, base=sub, rank=4, alpha=8, targets="all",
                             seed=17, graph=False, lr=0.0005, wd=0.0) as ref:
                    seed_nonzero_b(ref)
                    ref_init = {name: ref.read(name) for name in ref.names}
                    ref_losses = [ref.run(self.tokens, self.labels) for _ in range(2)]
                for options in (
                    dict(bf16=True, flash=True, checkpoint_blocks=False, graph=False),
                    dict(bf16=True, flash=True, checkpoint_blocks=True, graph=False),
                    dict(bf16=True, flash=True, checkpoint_blocks=True, graph=True),
                    dict(bf16=True, flash=True, nf4=True, checkpoint_blocks=True, graph=False),
                ):
                    with self.subTest(model_type=model_type, options=options):
                        with Decoder(saved_config, 1, 16, base=sub, rank=4, alpha=8, targets="all",
                                     seed=17, lr=0.0005, wd=0.0, backend="native", **options) as model:
                            for name, tensor in ref_init.items():
                                model.write(name, tensor)
                            losses = [model.run(self.tokens, self.labels) for _ in range(2)]
                            tolerance = 0.08 if options.get("nf4") else 0.03
                            np.testing.assert_allclose(losses, ref_losses, atol=tolerance)
                            for target in LORA_TARGETS:
                                key = (f"model.layers.0.self_attn.{target}.lora_B.weight"
                                       if target in ("q_proj", "k_proj", "v_proj", "o_proj")
                                       else f"model.layers.0.mlp.{target}.lora_B.weight")
                                self.assertFalse(np.array_equal(model.read(key), ref_init[key]), key)

    def test_nf4_single_targets_and_host_offload(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir = Path(root) / "base"
            untied_config = dict(FLASH_CONFIG, tie_word_embeddings=False)
            with Decoder(untied_config, 1, 16, seed=9) as base_model:
                base_model.export(base_dir, untied_config, "untied")
            saved_untied = read_config(base_dir)
            for target in ("k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                with self.subTest(target=target):
                    with Decoder(saved_untied, 1, 16, base=base_dir, rank=4, alpha=8, targets=target,
                                 bf16=True, flash=True, nf4=True, checkpoint_blocks=True,
                                 activation_storage="bf16-host", async_checkpoints=True, host_layers=3,
                                 backend="native", graph=False, lr=0.0005) as model:
                        initial = {name: model.read(name) for name in model.names}
                        loss_before = model.run(self.tokens, self.labels)
                        loss_after = model.run(self.tokens, self.labels)
                        self.assertTrue(np.isfinite(loss_before) and np.isfinite(loss_after))
                        self.assertTrue(all(f".{target}.lora_" in name for name in model.names))
                        updated = any(not np.array_equal(model.read(name), initial[name]) for name in model.names)
                        self.assertTrue(updated)

    def test_train_lm_resume_and_export_all_targets(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_tiny_dataset(root)
            for extra in ([], ["--nf4"]):
                label = "nf4" if extra else "bf16"
                full_dir = Path(root) / f"full-{label}"
                split_dir = Path(root) / f"split-{label}"
                common = [str(base_dir), str(train_path), str(valid_path)]
                flags = ["--rank", "4", "--alpha", "8", "--targets", "all", "--length", "16",
                         "--batch", "1", "--lr", "0.0005", "--bf16", "--flash", "--checkpoint-blocks",
                         "--backend", "native", "--no-kernel-cache", "--epochs", "2", *extra]
                with redirect_stdout(io.StringIO()):
                    fit(parser().parse_args([*common, str(full_dir), *flags]))
                    fit(parser().parse_args([*common, str(split_dir), *flags, "--stop-after", "2"]))
                    fit(parser().parse_args([*common, str(split_dir), *flags, "--resume"]))
                meta = json.loads((split_dir / "best/adapter_config.json").read_text(encoding="utf8"))
                self.assertEqual(meta["r"], 4)
                self.assertEqual(meta["lora_alpha"], 8)
                self.assertEqual(meta["target_modules"], list(LORA_TARGETS))
                full_metrics = json.loads((full_dir / "metrics.json").read_text(encoding="utf8"))
                split_metrics = json.loads((split_dir / "metrics.json").read_text(encoding="utf8"))
                np.testing.assert_allclose(split_metrics[-1]["valid_loss"],
                                           full_metrics[-1]["valid_loss"], atol=1e-4)
                self.assertEqual(split_metrics[-1]["lora_targets"], list(LORA_TARGETS))
                self.assertEqual(split_metrics[-1]["lora_alpha"], 8)
                with self.assertRaisesRegex(ValueError, "changed"):
                    fit(parser().parse_args([*common, str(split_dir),
                                             *[item if item != "all" else "qv" for item in flags],
                                             "--resume"]))


if __name__ == "__main__":
    unittest.main()
