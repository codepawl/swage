"""Exact parity, CUDA Graph, and CLI resume tests for SFT sequence packing."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

NATIVE_DIR = Path(__file__).resolve().parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

from decoder import Decoder
from train_lm import fit, pack_records, parser

BASE_CONFIG_64 = dict(
    model_type="llama",
    tie_word_embeddings=True,
    hidden_act="silu",
    hidden_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=192,
    num_hidden_layers=2,
    vocab_size=64,
    rms_norm_eps=1e-5,
    max_position_embeddings=64,
    eos_token_id=0,
)

BASE_CONFIG_128 = dict(
    model_type="qwen3",
    tie_word_embeddings=True,
    hidden_act="silu",
    hidden_size=256,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=384,
    num_hidden_layers=2,
    vocab_size=64,
    rms_norm_eps=1e-5,
    max_position_embeddings=64,
    eos_token_id=0,
)


def make_three_docs():
    doc_a = np.array([2, 3, 4, 5, 6, 7], dtype=np.int32)
    doc_b = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=np.int32)
    doc_c = np.array([20, 21, 22, 23, 24], dtype=np.int32)
    return [doc_a, doc_b, doc_c]


def make_unpacked_microbatches(documents, length):
    output = []
    for tokens in documents:
        inputs = np.zeros((1, length), dtype=np.int32)
        labels = np.full((1, length), -100, dtype=np.int32)
        size = len(tokens)
        inputs[0, :size] = tokens
        labels[0, :size - 1] = tokens[1:]
        labels[0, size - 1] = 0
        output.append((inputs, labels))
    return output


def make_packed_batch(documents, length):
    inputs = np.zeros((1, length), dtype=np.int32)
    labels = np.full((1, length), -100, dtype=np.int32)
    positions = np.zeros((1, length), dtype=np.int32)
    doc_ids = np.zeros((1, length), dtype=np.int32)
    cursor = 0
    for doc_index, tokens in enumerate(documents):
        size = len(tokens)
        inputs[0, cursor:cursor + size] = tokens
        labels[0, cursor:cursor + size - 1] = tokens[1:]
        labels[0, cursor + size - 1] = 0
        positions[0, cursor:cursor + size] = np.arange(size, dtype=np.int32)
        doc_ids[0, cursor:cursor + size] = doc_index
        cursor += size
    if cursor < length:
        doc_ids[0, cursor:] = len(documents)
    return inputs, labels, positions, doc_ids


class PackingConfigTests(unittest.TestCase):
    def test_bfd_packing_resets_positions_and_isolates_order(self):
        rows = [
            ([1, 2, 3, 4, 5], [2, 3, 4, 5, 0]),
            ([6, 7, 8], [7, 8, 0]),
            ([9, 10, 11, 12], [10, 11, 12, 0]),
            ([13, 14], [14, 0]),
        ]
        packed, stats = pack_records(rows, 8)
        self.assertEqual(stats["unpacked_rows"], 4)
        self.assertEqual(stats["packed_rows"], 2)
        self.assertEqual(packed[0][0], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(packed[0][2], [0, 1, 2, 3, 4, 0, 1, 2])
        self.assertEqual(packed[0][3], [0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(packed[1][0], [9, 10, 11, 12, 13, 14])
        self.assertEqual(packed[1][2], [0, 1, 2, 3, 0, 1])
        self.assertEqual(packed[1][3], [0, 0, 0, 0, 1, 1])

    def test_rejects_vendor_backends_with_packing(self):
        for backend in ("cudnn", "cutlass"):
            with self.assertRaises(ValueError):
                Decoder(BASE_CONFIG_64, 1, 16, rank=4, bf16=True, flash=True, backend=backend, packed=True)


class PackingGpuTests(unittest.TestCase):
    def assert_packed_matches_unpacked(self, config, *, bf16, flash, nf4=False, rank=0,
                                       alpha=None, targets=None, loss_tol=1e-5, weight_tol=1e-5):
        length = 32
        documents = make_three_docs()
        unpacked = make_unpacked_microbatches(documents, length)
        packed_item = make_packed_batch(documents, length)
        with (Decoder(config, 1, length, rank=rank, alpha=alpha, targets=targets, lr=1e-3,
                      bf16=bf16, flash=flash, nf4=nf4, backend="native", graph=False, seed=11) as reference,
              Decoder(config, 1, length, rank=rank, alpha=alpha, targets=targets, lr=1e-3,
                      bf16=bf16, flash=flash, nf4=nf4, backend="native", graph=False, seed=11, packed=True) as packed):
            ref_loss = reference.update(unpacked)
            pack_loss = packed.update([packed_item])
            self.assertAlmostEqual(ref_loss, pack_loss, delta=loss_tol)
            max_diff = 0.0
            for name in reference.names:
                diff = float(np.max(np.abs(reference.read(name) - packed.read(name))))
                max_diff = max(max_diff, diff)
            self.assertLessEqual(max_diff, weight_tol)

    def test_fp32_dense_causal_packing_parity(self):
        self.assert_packed_matches_unpacked(BASE_CONFIG_64, bf16=False, flash=False, loss_tol=1e-5, weight_tol=1e-5)

    def test_fp32_flash_packing_parity(self):
        self.assert_packed_matches_unpacked(BASE_CONFIG_64, bf16=False, flash=True, loss_tol=1e-5, weight_tol=2e-5)

    def test_bf16_flash_head64_packing_parity(self):
        self.assert_packed_matches_unpacked(
            BASE_CONFIG_64, bf16=True, flash=True, rank=4, alpha=8, targets="all", loss_tol=2e-2, weight_tol=2e-3
        )

    def test_bf16_flash_qwen3_head128_nf4_all_targets_parity(self):
        self.assert_packed_matches_unpacked(
            BASE_CONFIG_128, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            loss_tol=3e-2, weight_tol=3e-3,
        )

    def test_cuda_graph_replay_and_multi_batch_packing(self):
        length = 32
        sequences = [
            make_packed_batch(make_three_docs(), length),
            make_packed_batch([np.array([4, 5, 6, 7], dtype=np.int32), np.array([12, 13, 14, 15, 16], dtype=np.int32)], length),
            make_packed_batch([np.array([2, 8, 9, 10, 11, 12, 13], dtype=np.int32)], length),
            make_packed_batch([np.array([3, 4, 5], dtype=np.int32), np.array([6, 7, 8], dtype=np.int32),
                               np.array([9, 10, 11, 12], dtype=np.int32)], length),
        ]
        # Stack pairs into batch=2.
        batched = []
        for offset in (0, 2):
            left = sequences[offset]
            right = sequences[offset + 1]
            batched.append(tuple(np.concatenate([left[k], right[k]], axis=0) for k in range(4)))
        # Replay the pair sequence twice so CUDA Graph captures on step 2 and replays on steps 3 and 4.
        stream = batched + [batched[0], batched[1]]
        with (Decoder(BASE_CONFIG_64, 2, length, rank=4, alpha=8, targets="all", lr=1e-3,
                      bf16=True, flash=True, nf4=True, backend="auto", graph=False, seed=17, packed=True) as eager,
              Decoder(BASE_CONFIG_64, 2, length, rank=4, alpha=8, targets="all", lr=1e-3,
                      bf16=True, flash=True, nf4=True, backend="auto", graph=True, seed=17, packed=True) as graphed):
            for step_item in stream:
                eager_loss = eager.run(*step_item[:2], positions=step_item[2], documents=step_item[3])
                graph_loss = graphed.run(*step_item[:2], positions=step_item[2], documents=step_item[3])
                self.assertAlmostEqual(eager_loss, graph_loss, delta=1e-5)
            for name in eager.names:
                diff = float(np.max(np.abs(eager.read(name) - graphed.read(name))))
                self.assertLessEqual(diff, 1e-6)

    def test_invalid_packing_metadata_rejected(self):
        length = 16
        inputs, labels, positions, doc_ids = make_packed_batch([np.array([2, 3, 4], dtype=np.int32)], length)
        with Decoder(BASE_CONFIG_64, 1, length, rank=4, bf16=True, flash=True, backend="native", packed=True) as engine:
            bad_pos = positions.copy()
            bad_pos[0, 1] = length
            with self.assertRaises(ValueError):
                engine.run(inputs, labels, positions=bad_pos, documents=doc_ids)
            bad_doc = doc_ids.copy()
            bad_doc[0, 0] = 2
            bad_doc[0, 1] = 1
            with self.assertRaises(ValueError):
                engine.run(inputs, labels, positions=positions, documents=bad_doc)

    def test_train_lm_pack_stop_resume_and_valid_parity(self):
        with tempfile.TemporaryDirectory(prefix="swage-pack-cli-") as temp_name:
            root = Path(temp_name)
            base_dir = root / "base"
            base_dir.mkdir()
            vocab = {"<eos>": 0}
            for index in range(1, 64):
                vocab[f"t{index}"] = index
            tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t1"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.decoder = decoders.Sequence([])
            tokenizer.save(str(base_dir / "tokenizer.json"))
            with Decoder(BASE_CONFIG_64, 1, 32, seed=5) as model:
                model.export(base_dir, BASE_CONFIG_64, "tiny-pack")
            train_path = root / "train.jsonl"
            valid_path = root / "valid.jsonl"
            train_lines = [
                json.dumps({"text": "t2 t3 t4 t5 t6"}),
                json.dumps({"text": "t7 t8 t9 t10 t11 t12"}),
                json.dumps({"text": "t13 t14 t15 t16"}),
                json.dumps({"prompt": "t2 t3", "completion": "t4 t5 t6"}),
                json.dumps({"text": "t17 t18 t19 t20 t21 t22 t23"}),
                json.dumps({"text": "t24 t25 t26 t27 t28 t29 t30"}),
                json.dumps({"text": "t31 t32 t33 t34 t35 t36"}),
                json.dumps({"text": "t37 t38 t39 t40 t41 t42"}),
            ]
            valid_lines = [
                json.dumps({"text": "t2 t3 t4 t5"}),
                json.dumps({"text": "t10 t11 t12 t13"}),
            ]
            train_path.write_text("\n".join(train_lines), encoding="utf8")
            valid_path.write_text("\n".join(valid_lines), encoding="utf8")

            unpacked_dir = root / "unpacked"
            packed_dir = root / "packed"
            unpacked_buf = io.StringIO()
            with redirect_stdout(unpacked_buf):
                fit(parser().parse_args([
                    str(base_dir), str(train_path), str(valid_path), str(unpacked_dir),
                    "--rank", "4", "--alpha", "8", "--targets", "all", "--nf4",
                    "--backend", "native", "--length", "32", "--batch", "1",
                    "--epochs", "1", "--lr", "0.001", "--no-kernel-cache",
                ]))
            unpacked_init = json.loads(unpacked_buf.getvalue().splitlines()[1])["initial_valid_loss"]

            base_cli = [
                str(base_dir), str(train_path), str(valid_path), str(packed_dir),
                "--rank", "4", "--alpha", "8", "--targets", "all", "--nf4", "--pack",
                "--backend", "native", "--length", "32", "--batch", "1",
                "--epochs", "1", "--lr", "0.001", "--no-kernel-cache",
            ]
            stop_buf = io.StringIO()
            with redirect_stdout(stop_buf):
                fit(parser().parse_args(base_cli + ["--checkpoint-every", "1", "--stop-after", "1"]))
            stop_lines = [json.loads(line) for line in stop_buf.getvalue().splitlines()]
            self.assertEqual(stop_lines[0]["train_packing"]["packed_rows"], 2)
            packed_init = stop_lines[2]["initial_valid_loss"]
            self.assertAlmostEqual(unpacked_init, packed_init, delta=1e-2)

            resume_buf = io.StringIO()
            with redirect_stdout(resume_buf):
                fit(parser().parse_args(base_cli + ["--resume"]))
            metrics = json.loads((packed_dir / "metrics.json").read_text(encoding="utf8"))
            self.assertTrue(metrics[0]["pack"])
            self.assertEqual(metrics[0]["step"], 2)

    def test_target_tokens_per_step_resume_and_validation(self):
        with tempfile.TemporaryDirectory(prefix="swage-token-budget-") as temp_name:
            root = Path(temp_name)
            base_dir = root / "base"
            base_dir.mkdir()
            vocab = {"<eos>": 0}
            for index in range(1, 64):
                vocab[f"t{index}"] = index
            tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t1"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.decoder = decoders.Sequence([])
            tokenizer.save(str(base_dir / "tokenizer.json"))
            with Decoder(BASE_CONFIG_64, 1, 32, seed=9) as model:
                model.export(base_dir, BASE_CONFIG_64, "tiny-budget")
            train_path = root / "train.jsonl"
            valid_path = root / "valid.jsonl"
            train_lines = [
                json.dumps({"text": "t2 t3 t4 t5 t6 t7"}),
                json.dumps({"text": "t8 t9 t10 t11 t12 t13"}),
                json.dumps({"text": "t14 t15 t16 t17 t18 t19"}),
                json.dumps({"text": "t20 t21 t22 t23 t24 t25"}),
            ]
            train_path.write_text("\n".join(train_lines), encoding="utf8")
            valid_path.write_text(json.dumps({"text": "t2 t3 t4 t5"}), encoding="utf8")

            # Mutual exclusion with --accumulate-steps != 1
            with self.assertRaises(ValueError):
                fit(parser().parse_args([
                    str(base_dir), str(train_path), str(valid_path), str(root / "bad"),
                    "--rank", "4", "--accumulate-steps", "2", "--target-tokens-per-step", "10",
                ]))

            # Actionable oversized prompt/completion hint naming exact token length
            oversized = root / "oversized.jsonl"
            oversized.write_text(json.dumps({"prompt": "t2 t3 t4 t5", "completion": "t6 t7 t8 t9"}), encoding="utf8")
            with self.assertRaises(ValueError) as ctx:
                fit(parser().parse_args([
                    str(base_dir), str(oversized), str(valid_path), str(root / "bad_len"),
                    "--rank", "4", "--length", "6",
                ]))
            self.assertIn("--length 8", str(ctx.exception))

            # Unpacked dynamic token budget with mid-epoch pause/resume
            out_dir = root / "budget_run"
            args = [
                str(base_dir), str(train_path), str(valid_path), str(out_dir),
                "--rank", "4", "--alpha", "8", "--targets", "all", "--nf4",
                "--backend", "native", "--length", "16", "--batch", "1",
                "--target-tokens-per-step", "12", "--epochs", "1", "--lr", "0.001", "--no-kernel-cache",
            ]
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(args + ["--checkpoint-every", "1", "--stop-after", "1"]))
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args(args + ["--resume"]))
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual(metrics[0]["target_tokens_per_step"], 12)
            self.assertEqual(metrics[0]["step"], 2)


if __name__ == "__main__":
    unittest.main()
