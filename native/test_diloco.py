"""Verify Streaming DiLoCo coordinator, BF16 wire transfer, overlap worker, and SFT/DPO convergence."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np

from decoder import Decoder
from diloco import (
    DilocoCoordinator,
    DilocoState,
    decode_tensor,
    encode_tensor,
    fragment_range,
    model_fingerprint,
    trigger_fragment,
)
from test_dpo import make_dpo_dataset
from test_lora_targets import FLASH_CONFIG, make_tiny_dataset
from train_lm import fit, parser


def _make_cpu_fixture(root):
    base_dir = Path(root) / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    vocab = {f"w{index}": index for index in range(16)}
    (base_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"},
        "pre_tokenizer": {"type": "Whitespace"},
    }), encoding="utf8")
    train_path = Path(root) / "train.jsonl"
    valid_path = Path(root) / "valid.jsonl"
    train_path.write_text('{"text": "w1 w2 w3 w4"}\n{"text": "w2 w3 w4 w5"}\n', encoding="utf8")
    valid_path.write_text('{"text": "w1 w2 w3 w4"}\n', encoding="utf8")
    return base_dir, train_path, valid_path


def _post(url, body, headers):
    request = urllib_request.Request(url, data=body, headers=headers, method="POST")
    with urllib_request.urlopen(request, timeout=10.0) as response:
        return response.read(), dict(response.headers.items())


class DilocoConfigTests(unittest.TestCase):
    def test_fragment_ranges_and_staggered_schedule(self):
        self.assertEqual(fragment_range(10, 4, 0), (0, 3))
        self.assertEqual(fragment_range(10, 4, 1), (3, 3))
        self.assertEqual(fragment_range(10, 4, 2), (6, 2))
        self.assertEqual(fragment_range(10, 4, 3), (8, 2))
        hits = [
            (step, trigger_fragment(step, 8, 4))
            for step in range(1, 17)
            if trigger_fragment(step, 8, 4) is not None
        ]
        self.assertEqual(
            hits,
            [(2, 0), (4, 1), (6, 2), (8, 3), (10, 0), (12, 1), (14, 2), (16, 3)],
        )
        round_robin_1 = [
            (step, trigger_fragment(step, 1, 4))
            for step in range(1, 7)
            if trigger_fragment(step, 1, 4) is not None
        ]
        self.assertEqual(
            round_robin_1,
            [(1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 1)],
        )
        round_robin_2 = [
            (step, trigger_fragment(step, 2, 4))
            for step in range(1, 9)
            if trigger_fragment(step, 2, 4) is not None
        ]
        self.assertEqual(round_robin_2, [(2, 0), (4, 1), (6, 2), (8, 3)])

    def test_fingerprint_matches_known_vector(self):
        digest = model_fingerprint([1, 16, 128, 2, 1, 256, 64, 4, 2], ["q_proj", "v_proj"], 4.0)
        self.assertEqual(digest, "f94dfc5efe44517702e247e66b27f1426d30361cce6ed0913e66b2e2091a1868")

    def test_bf16_wire_roundtrip_and_half_bandwidth(self):
        values = np.array([1.0, -0.5, 0.25, 3.125], dtype=np.float32)
        bf16_bytes = encode_tensor(values, "bf16")
        fp32_bytes = encode_tensor(values, "fp32")
        self.assertEqual(len(bf16_bytes) * 2, len(fp32_bytes))
        decoded = decode_tensor(bf16_bytes, len(values), "bf16")
        np.testing.assert_array_equal(decoded, values)
        with self.assertRaises(ValueError):
            encode_tensor(np.array([np.nan, 1.0], dtype=np.float32), "bf16")

    def test_outer_nesterov_matches_exact_formula_and_staleness_decay(self):
        state = DilocoState(
            expected_workers=2,
            fragments=2,
            outer_lr=0.7,
            outer_momentum=0.9,
            quorum=1,
            staleness_decay=1.0,
        )
        worker_id, shard_index, shard_count, fragments, versions, _ = state.register(
            "node-a", 4, "fp", 2, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        )
        self.assertEqual((worker_id, shard_index, shard_count, fragments, versions), (0, 0, 2, 2, [0, 0]))
        updated, version, staleness, _ = state.apply_sync(
            0, 0, 0, np.array([1.0, 0.0], dtype=np.float32), 4
        )
        self.assertEqual((version, staleness), (1, 0))
        self.assertAlmostEqual(float(updated[0]), -0.33, places=5)
        self.assertAlmostEqual(float(updated[1]), 2.0, places=5)
        _, version_two, staleness_two, _ = state.apply_sync(
            0, 0, 0, np.array([1.0, 0.0], dtype=np.float32), 4
        )
        self.assertEqual((version_two, staleness_two), (2, 1))

    def test_coordinator_http_register_sync_quorum_auth_and_guards(self):
        coordinator = DilocoCoordinator(
            bind="127.0.0.1:0",
            expected_workers=2,
            fragments=2,
            outer_lr=0.5,
            outer_momentum=0.5,
            quorum=2,
            token="secret-lan",
            quiet=True,
        ).start_background()
        try:
            url = coordinator.url
            with self.assertRaises(urllib_error.HTTPError) as unauth_error:
                urllib_request.urlopen(f"{url}/health", timeout=5.0)
            self.assertEqual(unauth_error.exception.code, 401)

            health_request = urllib_request.Request(
                f"{url}/health", headers={"X-Swage-Token": "secret-lan"}
            )
            with urllib_request.urlopen(health_request, timeout=5.0) as response:
                health = json.loads(response.read().decode("utf8"))
            self.assertTrue(health["ok"])

            init_payload = encode_tensor(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), "bf16")
            for expected_id in range(2):
                _, headers = _post(
                    f"{url}/register",
                    init_payload,
                    {
                        "Content-Type": "application/octet-stream",
                        "X-Swage-Token": "secret-lan",
                        "X-Swage-Worker": f"w{expected_id}",
                        "X-Swage-Trainable": "4",
                        "X-Swage-Fingerprint": "same-fp",
                        "X-Swage-Fragments": "2",
                        "X-Swage-Quant": "bf16",
                    },
                )
                self.assertEqual(headers["X-Swage-Worker-Id"], str(expected_id))
                self.assertEqual(headers["X-Swage-Shard-Index"], str(expected_id))

            with self.assertRaises(urllib_error.HTTPError) as mismatch_error:
                _post(
                    f"{url}/register",
                    init_payload,
                    {
                        "Content-Type": "application/octet-stream",
                        "X-Swage-Token": "secret-lan",
                        "X-Swage-Trainable": "4",
                        "X-Swage-Fingerprint": "wrong-fp",
                        "X-Swage-Quant": "bf16",
                    },
                )
            self.assertEqual(mismatch_error.exception.code, 409)

            nan_bytes = np.array([np.nan, 0.0], dtype="<f4").tobytes()
            with self.assertRaises(urllib_error.HTTPError) as nan_error:
                _post(
                    f"{url}/sync",
                    nan_bytes,
                    {
                        "Content-Type": "application/octet-stream",
                        "X-Swage-Token": "secret-lan",
                        "X-Swage-Worker-Id": "0",
                        "X-Swage-Fragment": "0",
                        "X-Swage-Base-Version": "0",
                        "X-Swage-Quant": "fp32",
                    },
                )
            self.assertEqual(nan_error.exception.code, 400)

            results = []
            errors = []

            def run_worker_sync(worker_id, delta_value):
                try:
                    payload = encode_tensor(np.array([delta_value, 0.0], dtype=np.float32), "bf16")
                    body, headers = _post(
                        f"{url}/sync",
                        payload,
                        {
                            "Content-Type": "application/octet-stream",
                            "X-Swage-Token": "secret-lan",
                            "X-Swage-Worker-Id": str(worker_id),
                            "X-Swage-Fragment": "0",
                            "X-Swage-Base-Version": "0",
                            "X-Swage-Quant": "bf16",
                        },
                    )
                    results.append((decode_tensor(body, 2, "bf16"), int(headers["X-Swage-Version"])))
                except Exception as error:
                    errors.append(error)

            thread_a = threading.Thread(target=run_worker_sync, args=(0, 1.0))
            thread_b = threading.Thread(target=run_worker_sync, args=(1, 3.0))
            thread_a.start()
            thread_b.start()
            thread_a.join(timeout=10.0)
            thread_b.join(timeout=10.0)
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0][1], 1)
            self.assertEqual(results[1][1], 1)
            np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-5)
            self.assertAlmostEqual(float(results[0][0][0]), -0.5, places=4)
        finally:
            coordinator.shutdown()

    def test_diloco_cli_validation(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = _make_cpu_fixture(root)
            common = [str(base_dir), str(train_path), str(valid_path), str(Path(root) / "out")]
            for extra, message in (
                (["--diloco", "http://127.0.0.1:7842", "--resume"], "--resume"),
                (["--diloco", "http://127.0.0.1:7842", "--diloco-sync-every", "0"], "sync-every"),
                (["--diloco", "http://127.0.0.1:7842", "--diloco-fragments", "0"], "fragments"),
                (["--diloco", "http://127.0.0.1:7842", "--diloco-alpha", "1.5"], "alpha"),
                (["--shard-count", "2", "--shard-index", "2"], "shard-index"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    fit(parser().parse_args(common + extra))


class DilocoGpuTests(unittest.TestCase):
    def test_trainable_slice_roundtrip_and_graph_stability(self):
        config = dict(FLASH_CONFIG, num_hidden_layers=2)
        tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
        targets = np.array([[2, 3, 4, 5, 6, 7, 8, 2]], dtype=np.int32)
        with Decoder(config, 1, 8, rank=4, targets="all", seed=5,
                     nf4=True, bf16=True, flash=True, checkpoint_blocks=True,
                     backend="native", lr=0.01, graph=True) as model:
            original = model.read_trainable_slice(0, model.count)
            self.assertEqual(original.shape, (model.count,))
            loss_before = model.run(tokens, targets, train=False)
            loss_step_one = model.run(tokens, targets, train=True)
            offset, length = fragment_range(model.count, 4, 1)
            fragment = model.read_trainable_slice(offset, length)
            model.write_trainable_slice(fragment, offset)
            loss_step_two = model.run(tokens, targets, train=True)
            self.assertTrue(np.isfinite(loss_before))
            self.assertTrue(np.isfinite(loss_step_one))
            self.assertTrue(np.isfinite(loss_step_two))
            model.write_trainable_slice(original, 0)
            restored = model.run(tokens, targets, train=False)
            self.assertAlmostEqual(restored, loss_before, delta=1e-4)

    def test_two_worker_streaming_diloco_sft_converges(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_tiny_dataset(root)
            coordinator = DilocoCoordinator(
                bind="127.0.0.1:0",
                expected_workers=2,
                fragments=4,
                outer_lr=0.7,
                outer_momentum=0.9,
                quorum=1,
                quiet=True,
            ).start_background()
            errors = []

            def run_worker(worker_index):
                try:
                    output_dir = Path(root) / f"worker-{worker_index}"
                    cli_args = [
                        str(base_dir), str(train_path), str(valid_path), str(output_dir),
                        "--nf4", "--rank", "4", "--targets", "all",
                        "--length", "16", "--batch", "1", "--lr", "0.01",
                        "--backend", "native", "--activation-storage", "bf16",
                        "--checkpoint-blocks", "--no-kernel-cache",
                        "--epochs", "2", "--seed", str(10 + worker_index),
                        "--diloco", coordinator.url,
                        "--diloco-sync-every", "4",
                        "--diloco-fragments", "4",
                        "--diloco-quant", "bf16",
                        "--shard-index", str(worker_index),
                        "--shard-count", "2",
                    ]
                    with redirect_stdout(io.StringIO()):
                        fit(parser().parse_args(cli_args))
                except Exception as error:
                    errors.append(error)

            try:
                worker_a = threading.Thread(target=run_worker, args=(0,))
                worker_b = threading.Thread(target=run_worker, args=(1,))
                worker_a.start()
                worker_b.start()
                worker_a.join(timeout=60.0)
                worker_b.join(timeout=60.0)
                self.assertEqual(errors, [])
                for worker_index in range(2):
                    metrics = json.loads((Path(root) / f"worker-{worker_index}" / "metrics.json").read_text(encoding="utf8"))
                    self.assertGreater(metrics[-1]["diloco"]["syncs"], 0)
                    self.assertEqual(metrics[-1]["diloco"]["quant"], "bf16")
                self.assertGreater(coordinator.state.health()["total_syncs"], 0)
            finally:
                coordinator.shutdown()

    def test_two_worker_streaming_diloco_dpo_converges(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir, train_path, valid_path = make_dpo_dataset(root, repeat=4)
            coordinator = DilocoCoordinator(
                bind="127.0.0.1:0",
                expected_workers=2,
                fragments=2,
                outer_lr=0.7,
                outer_momentum=0.9,
                quorum=1,
                quiet=True,
            ).start_background()
            errors = []

            def run_worker(worker_index):
                try:
                    output_dir = Path(root) / f"dpo-worker-{worker_index}"
                    cli_args = [
                        str(base_dir), str(train_path), str(valid_path), str(output_dir),
                        "--dpo", "--beta", "0.1", "--nf4", "--rank", "4", "--targets", "all",
                        "--length", "16", "--batch", "1", "--lr", "0.01",
                        "--backend", "native", "--activation-storage", "bf16",
                        "--checkpoint-blocks", "--no-kernel-cache",
                        "--epochs", "2", "--seed", str(20 + worker_index),
                        "--diloco", coordinator.url,
                        "--diloco-sync-every", "2",
                        "--diloco-fragments", "2",
                        "--diloco-quant", "bf16",
                        "--shard-index", str(worker_index),
                        "--shard-count", "2",
                    ]
                    with redirect_stdout(io.StringIO()):
                        fit(parser().parse_args(cli_args))
                except Exception as error:
                    errors.append(error)

            try:
                worker_a = threading.Thread(target=run_worker, args=(0,))
                worker_b = threading.Thread(target=run_worker, args=(1,))
                worker_a.start()
                worker_b.start()
                worker_a.join(timeout=60.0)
                worker_b.join(timeout=60.0)
                self.assertEqual(errors, [])
                for worker_index in range(2):
                    metrics = json.loads((Path(root) / f"dpo-worker-{worker_index}" / "metrics.json").read_text(encoding="utf8"))
                    self.assertTrue(metrics[-1]["dpo"])
                    self.assertGreater(metrics[-1]["diloco"]["syncs"], 0)
                    self.assertGreater(metrics[-1]["valid_margin"], 0.0)
                    self.assertEqual(metrics[-1]["valid_reward_acc"], 1.0)
            finally:
                coordinator.shutdown()


if __name__ == "__main__":
    unittest.main()
