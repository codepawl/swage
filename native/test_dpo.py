"""Verify single-GPU DPO (lora_enabled toggle, exact finite-diff gradients, CLI resume)."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from decoder import Decoder, read_config
from memory_plan import auto_fit, plan
from test_lora_targets import FLASH_CONFIG, make_tiny_dataset
from train_lm import dpo_records, epoch_order, fit, parser


def make_dpo_dataset(root, repeat=1):
    base_dir, _, _ = make_tiny_dataset(root)
    train_path = Path(root) / "dpo_train.jsonl"
    valid_path = Path(root) / "dpo_valid.jsonl"
    train_rows = [
        {"prompt": "w1 w2", "chosen": " w3 w4", "rejected": " w5 w6"},
        {"prompt": "w2 w3", "chosen": " w4 w5", "rejected": " w6 w7"},
    ] * repeat
    valid_rows = [
        {"prompt": "w1 w2", "chosen": " w3 w4", "rejected": " w5 w6"},
    ]
    train_path.write_text("\n".join(json.dumps(item) for item in train_rows) + "\n", encoding="utf8")
    valid_path.write_text("\n".join(json.dumps(item) for item in valid_rows) + "\n", encoding="utf8")
    return base_dir, train_path, valid_path


class DpoConfigTests(unittest.TestCase):
    def _make_cpu_fixture(self, root):
        base_dir = Path(root) / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        vocab = {f"w{index}": index for index in range(16)}
        (base_dir / "tokenizer.json").write_text(json.dumps({
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
            "pre_tokenizer": {"type": "Whitespace"},
        }), encoding="utf8")
        train_path = Path(root) / "dpo_train.jsonl"
        valid_path = Path(root) / "dpo_valid.jsonl"
        train_rows = [
            {"prompt": "w1 w2", "chosen": " w3 w4", "rejected": " w5 w6"},
            {"prompt": "w2 w3", "chosen": " w4 w5", "rejected": " w6 w7"},
        ]
        valid_rows = [
            {"prompt": "w1 w2", "chosen": " w3 w4", "rejected": " w5 w6"},
        ]
        train_path.write_text("\n".join(json.dumps(item) for item in train_rows) + "\n", encoding="utf8")
        valid_path.write_text("\n".join(json.dumps(item) for item in valid_rows) + "\n", encoding="utf8")
        return base_dir, train_path, valid_path

    def test_dpo_records_masks_prompt_and_rejects_oversized(self):
        from tokenizers import Tokenizer

        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, _ = self._make_cpu_fixture(root)
            tokenizer = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
            pairs = dpo_records(train_path, tokenizer, eos=2, length=16)
            self.assertEqual(len(pairs), 2)
            for branch in pairs[0]:
                inputs, labels = branch
                self.assertEqual(len(inputs), len(labels))
                self.assertEqual(labels[0], -100)
                self.assertTrue(all(target != -100 for target in labels[1:]))
            with self.assertRaisesRegex(ValueError, "--length 4"):
                dpo_records(train_path, tokenizer, eos=2, length=3)

    def test_dpo_cli_validation(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = self._make_cpu_fixture(root)
            common = [str(base_dir), str(train_path), str(valid_path), str(Path(root) / "out"), "--dpo"]
            for extra, message in (
                (["--scratch"], "positive --rank"),
                (["--rank", "0"], "positive --rank"),
                (["--rank", "4", "--batch", "2"], "--batch 1"),
                (["--rank", "4", "--pack"], "--pack"),
                (["--rank", "4", "--target-tokens-per-step", "32"], "--target-tokens-per-step"),
                (["--rank", "4", "--beta", "0"], "--beta"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    fit(parser().parse_args(common + extra))

    def test_memory_plan_and_auto_fit_dpo_overhead(self):
        qwen_7b = dict(
            model_type="qwen2", tie_word_embeddings=False, hidden_act="silu",
            hidden_size=3584, num_attention_heads=28, num_key_value_heads=4,
            intermediate_size=18944, num_hidden_layers=28, vocab_size=152064,
            rms_norm_eps=1e-6, max_position_embeddings=32768,
        )
        sft = plan(qwen_7b, 1, 8192, 16, targets="all", accumulate_steps=1, dpo=False)
        dpo_one = plan(qwen_7b, 1, 8192, 16, targets="all", accumulate_steps=1, dpo=True)
        dpo_two = plan(qwen_7b, 1, 8192, 16, targets="all", accumulate_steps=2, dpo=True)
        self.assertEqual(
            dpo_one["components_bytes"]["optimizer_and_adapters"]
            - sft["components_bytes"]["optimizer_and_adapters"],
            4 * sft["trainable"],
        )
        self.assertEqual(
            dpo_two["components_bytes"]["optimizer_and_adapters"]
            - sft["components_bytes"]["optimizer_and_adapters"],
            8 * sft["trainable"],
        )
        self.assertIn("DPO gradient buffer", dpo_one["assumptions"])
        with self.assertRaisesRegex(ValueError, "--batch 1"):
            plan(qwen_7b, 2, 8192, 16, targets="all", dpo=True)
        fit_dpo = auto_fit(
            qwen_7b, 1, 8192, 16, targets="all", accumulate_steps=1, dpo=True,
            vram_bytes=12 * 10**9, ram_bytes=32 * 10**9,
        )
        self.assertTrue(fit_dpo["fits"])
        self.assertLessEqual(fit_dpo["budget_bytes"], 12 * 10**9)

    def test_epoch_order_cross_language_vectors(self):
        self.assertEqual(epoch_order(42, 1, 10), [2, 3, 9, 7, 5, 8, 6, 4, 0, 1])
        self.assertEqual(epoch_order(42, 2, 10), [0, 8, 1, 6, 4, 3, 5, 9, 2, 7])
        self.assertEqual(epoch_order(42, 1, 0), [])
        self.assertEqual(epoch_order(42, 1, 1), [0])


class DpoGpuTests(unittest.TestCase):
    def test_reference_toggle_matches_untouched_base(self):
        config = dict(FLASH_CONFIG, num_hidden_layers=2)
        tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
        targets = np.full_like(tokens, -100)
        targets[0, 3:] = [5, 6, 7, 8, 2]
        with tempfile.TemporaryDirectory() as root:
            base_dir = Path(root) / "base"
            with Decoder(config, 1, 8, seed=7) as base_model:
                base_model.export(base_dir, config, "tiny-base")
            loaded = read_config(base_dir)
            with Decoder(loaded, 1, 8, base=base_dir, rank=4, targets="all",
                         nf4=True, bf16=True, flash=True, checkpoint_blocks=True,
                         backend="native", lr=0.05, graph=False) as model:
                base_logprob = model.logprob(tokens, targets, use_lora=False)
                init_pol_logprob = model.logprob(tokens, targets, use_lora=True)
                self.assertAlmostEqual(base_logprob, init_pol_logprob, delta=1e-5)
                for _ in range(4):
                    model.run(tokens, targets, train=True)
                after_ref_logprob = model.logprob(tokens, targets, use_lora=False)
                after_pol_logprob = model.logprob(tokens, targets, use_lora=True)
                self.assertAlmostEqual(after_ref_logprob, base_logprob, delta=1e-5)
                self.assertGreater(abs(after_pol_logprob - base_logprob), 1e-3)

    def test_dpo_finite_difference_gradient_direction_fp32(self):
        config = dict(
            model_type="llama", tie_word_embeddings=True, hidden_act="silu",
            hidden_size=32, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=64, num_hidden_layers=2, vocab_size=24,
            rms_norm_eps=1e-5, max_position_embeddings=16,
        )
        chosen_x = np.array([[1, 2, 3, 4, 5, 0, 0, 0]], dtype=np.int32)
        chosen_y = np.array([[-100, -100, 4, 5, 2, -100, -100, -100]], dtype=np.int32)
        rejected_x = np.array([[1, 2, 6, 7, 8, 0, 0, 0]], dtype=np.int32)
        rejected_y = np.array([[-100, -100, 7, 8, 2, -100, -100, -100]], dtype=np.int32)
        beta = 0.2

        def dpo_loss(model, ref_pair):
            pol_w = model.logprob(chosen_x, chosen_y, use_lora=True)
            pol_l = model.logprob(rejected_x, rejected_y, use_lora=True)
            margin = beta * ((pol_w - ref_pair[0]) - (pol_l - ref_pair[1]))
            return math.log1p(math.exp(-margin))

        with Decoder(config, 1, 8, rank=2, targets="all", seed=19, lr=1e-3, wd=0.0, graph=False) as model:
            rng = np.random.default_rng(123)
            for name in model.names:
                if ".lora_B." in name:
                    current = model.read(name)
                    model.write(name, rng.normal(0, 0.1, current.shape).astype(np.float32))
            ref_pair = (
                model.logprob(chosen_x, chosen_y, use_lora=False),
                model.logprob(rejected_x, rejected_y, use_lora=False),
            )
            snapshot = {name: model.read(name).copy() for name in model.names}
            # Inspect one-step AdamW direction with tiny lr vs exact finite differences on a few entries.
            base_loss = dpo_loss(model, ref_pair)
            fd_grads = {}
            eps = 1e-3
            target_name = [name for name in model.names if ".lora_B." in name][0]
            values = snapshot[target_name].copy()
            for flat_idx in range(min(6, values.size)):
                orig = values.flat[flat_idx]
                values.flat[flat_idx] = orig + eps
                model.write(target_name, values)
                plus_loss = dpo_loss(model, ref_pair)
                values.flat[flat_idx] = orig - eps
                model.write(target_name, values)
                minus_loss = dpo_loss(model, ref_pair)
                values.flat[flat_idx] = orig
                fd_grads[flat_idx] = (plus_loss - minus_loss) / (2.0 * eps)
            model.write(target_name, snapshot[target_name])
            stats = model.update_dpo_group(
                [((chosen_x, chosen_y), (rejected_x, rejected_y))],
                [ref_pair], beta=beta, lr=1e-3, max_grad_norm=0.0,
            )
            self.assertAlmostEqual(stats["loss"], base_loss, delta=1e-4)
            updated = model.read(target_name)
            for flat_idx, grad_val in fd_grads.items():
                delta = updated.flat[flat_idx] - snapshot[target_name].flat[flat_idx]
                # On Adam step 1 with wd=0, delta == -lr * sign(grad).
                if abs(grad_val) > 1e-4:
                    self.assertLess(delta * grad_val, 0.0)

    def test_dpo_trains_margin_with_graph_and_accum(self):
        config = dict(FLASH_CONFIG, num_hidden_layers=2)
        pair_a = (
            (np.array([[1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 4, 5, 2] + [-100] * 11], np.int32)),
            (np.array([[1, 2, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 7, 8, 2] + [-100] * 11], np.int32)),
        )
        pair_b = (
            (np.array([[2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 5, 6, 2] + [-100] * 11], np.int32)),
            (np.array([[2, 3, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 10, 11, 2] + [-100] * 11], np.int32)),
        )
        with Decoder(config, 1, 16, rank=4, targets="all", seed=11,
                     nf4=True, bf16=True, flash=True, checkpoint_blocks=True,
                     backend="native", lr=0.01, graph=True) as model:
            refs = [
                (model.logprob(*pair_a[0], use_lora=False), model.logprob(*pair_a[1], use_lora=False)),
                (model.logprob(*pair_b[0], use_lora=False), model.logprob(*pair_b[1], use_lora=False)),
            ]
            first = model.update_dpo_group([pair_a, pair_b], refs, beta=0.1, max_grad_norm=1.0)
            last = first
            for _ in range(10):
                last = model.update_dpo_group([pair_a, pair_b], refs, beta=0.1, max_grad_norm=1.0)
            self.assertLess(last["loss"], first["loss"])
            self.assertGreater(last["margin"], 0.0)
            self.assertEqual(last["accuracy"], 1.0)

    def test_dpo_single_pair_inplace_gradient_with_graph(self):
        config = dict(FLASH_CONFIG, num_hidden_layers=2)
        pair_a = (
            (np.array([[1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 4, 5, 2] + [-100] * 11], np.int32)),
            (np.array([[1, 2, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int32),
             np.array([[-100, -100, 7, 8, 2] + [-100] * 11], np.int32)),
        )
        with Decoder(config, 1, 16, rank=4, targets="all", seed=17,
                     nf4=True, bf16=True, flash=True, checkpoint_blocks=True,
                     backend="native", lr=0.01, graph=True) as model:
            ref_pair = (model.logprob(*pair_a[0], use_lora=False), model.logprob(*pair_a[1], use_lora=False))
            first = model.update_dpo_group([pair_a], [ref_pair], beta=0.1, max_grad_norm=1.0)
            last = first
            for _ in range(8):
                last = model.update_dpo_group([pair_a], [ref_pair], beta=0.1, max_grad_norm=1.0)
            self.assertLess(last["loss"], first["loss"])
            self.assertGreater(last["margin"], 0.0)
            self.assertEqual(last["accuracy"], 1.0)

    def test_dpo_cli_stop_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_dpo_dataset(root, repeat=2)
            run_dir = Path(root) / "dpo-run"
            args = [
                str(base_dir), str(train_path), str(valid_path), str(run_dir),
                "--dpo", "--beta", "0.1", "--nf4", "--rank", "4", "--targets", "all",
                "--length", "16", "--batch", "1", "--lr", "0.01", "--backend", "native",
                "--activation-storage", "bf16", "--checkpoint-blocks", "--no-kernel-cache",
                "--epochs", "1", "--checkpoint-every", "1",
            ]
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(args + ["--stop-after", "1"]))
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(args + ["--resume"]))
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf8"))
            self.assertTrue(metrics[0]["dpo"])
            self.assertEqual(metrics[0]["beta"], 0.1)
            self.assertIn("valid_reward_acc", metrics[0])
            self.assertIn("valid_margin", metrics[0])
            self.assertTrue((run_dir / "best" / "adapter_model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
