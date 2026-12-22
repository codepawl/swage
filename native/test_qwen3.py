"""Tied heads, Qwen3 replay, VRAM estimates and held-out checkpoint selection."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from compare_nf4 import Selection
from decoder import Decoder, shape, specs
from memory_plan import auto_fit, plan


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
        decoupled = dict(CONFIG, head_dim=128)
        self.assertEqual(shape(decoupled, 1, 4, 4), (1, 4, 128, 2, 1, 192, 37, 4, 2))
        decoupled_specs = dict(specs(
            shape(decoupled, 1, 4, 4), True, False, True, ("q_proj", "k_proj", "v_proj", "o_proj"), head_dim=128
        ))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.q_proj.weight"], (256, 128))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.q_proj.lora_A.weight"], (4, 128))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.q_proj.lora_B.weight"], (256, 4))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.q_norm.weight"], (128,))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.k_proj.weight"], (128, 128))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.k_norm.weight"], (128,))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.v_proj.weight"], (128, 128))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.o_proj.weight"], (128, 256))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.o_proj.lora_A.weight"], (4, 256))
        self.assertEqual(decoupled_specs["model.layers.0.self_attn.o_proj.lora_B.weight"], (128, 4))
        for bad_head_dim in (0, 63, 128.0, True):
            with self.assertRaises(ValueError):
                shape(dict(CONFIG, head_dim=bad_head_dim), 1, 4, 4)
        indivisible = dict(CONFIG, hidden_size=18, num_attention_heads=4, num_key_value_heads=2)
        indivisible.pop("head_dim", None)
        with self.assertRaises(ValueError):
            shape(indivisible, 1, 4, 4)
        self.assertEqual(shape(dict(indivisible, head_dim=6), 1, 4, 4)[2], 18)
        with self.assertRaises(ValueError):
            plan(CONFIG, 1, 4, 4, host_embeddings=True)

    def test_qwen3_06b_and_4b_decoupled_plans(self):
        qwen3_06b = dict(
            model_type="qwen3", hidden_act="silu", hidden_size=1024, head_dim=128,
            num_attention_heads=16, num_key_value_heads=8, intermediate_size=3072,
            num_hidden_layers=28, vocab_size=151936, tie_word_embeddings=True,
            rms_norm_eps=1e-6, max_position_embeddings=40960, rope_theta=1000000.,
        )
        qwen3_4b = dict(
            model_type="qwen3", hidden_act="silu", hidden_size=2560, head_dim=128,
            num_attention_heads=32, num_key_value_heads=8, intermediate_size=9728,
            num_hidden_layers=36, vocab_size=151936, tie_word_embeddings=True,
            rms_norm_eps=1e-6, max_position_embeddings=40960, rope_theta=1000000.,
        )
        for model_config, q_width, kv_width in ((qwen3_06b, 2048, 1024), (qwen3_4b, 4096, 1024)):
            hidden = model_config["hidden_size"]
            intermediate = model_config["intermediate_size"]
            layers = model_config["num_hidden_layers"]
            budget = plan(model_config, 1, 2048, 4, targets="all")
            expected_trainable = layers * 4 * (
                2 * (q_width + hidden) + 2 * (kv_width + hidden) + 3 * (intermediate + hidden)
            )
            expected_projections = layers * hidden * (2 * q_width + 2 * kv_width + 3 * intermediate)
            expected_nf4 = expected_projections // 2 + expected_projections // 64 * 2
            self.assertEqual(budget["trainable"], expected_trainable)
            self.assertEqual(budget["components_bytes"]["nf4"], expected_nf4)
            self.assertEqual(budget["components_bytes"]["query_key_norm"], 8 * 2048 * (q_width + kv_width))
            fit_result = auto_fit(
                model_config, 1, 2048, 4, targets="all",
                vram_bytes=12 * 10**9, ram_bytes=32 * 10**9,
            )
            self.assertTrue(fit_result["fits"])
            self.assertLessEqual(fit_result["plan"]["budget_bytes"] if "plan" in fit_result else fit_result["budget_bytes"], 12 * 10**9)

    def test_decoupled_head_dim_finite_difference(self):
        regimes = (
            dict(CONFIG, hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=8, intermediate_size=24),
            dict(CONFIG, hidden_size=24, num_attention_heads=2, num_key_value_heads=1,
                 head_dim=8, intermediate_size=32),
            dict(CONFIG, hidden_size=18, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=6, intermediate_size=28),
        )
        inputs = np.array([[1, 2, 1, 4, 6]], dtype=np.int32)
        labels = np.array([[2, 1, 4, -100, 0]], dtype=np.int32)
        for model_config in regimes:
            with self.subTest(hidden=model_config["hidden_size"], head_dim=model_config["head_dim"]):
                with Decoder(model_config, 1, 5, graph=False, lr=0.001, wd=0.0, seed=13) as engine:
                    snapshot = {name: engine.read(name) for name in engine.names}
                    engine.run(inputs, labels)
                    grads = engine.read(-1) * 10.0
                    for name, weight in snapshot.items():
                        engine.write(name, weight)
                    offset = 0
                    for name, weight in snapshot.items():
                        tensor_grad = grads[offset:offset + weight.size]
                        index = int(np.argmax(np.abs(tensor_grad)))
                        offset += weight.size
                        self.assertGreater(abs(float(tensor_grad[index])), 1e-5, name)
                        perturbed = weight.copy()
                        step = 0.001
                        perturbed.flat[index] += step
                        engine.write(name, perturbed)
                        high = engine.run(inputs, labels, train=False)
                        perturbed.flat[index] -= 2.0 * step
                        engine.write(name, perturbed)
                        low = engine.run(inputs, labels, train=False)
                        engine.write(name, weight)
                        numeric = (high - low) / (2.0 * step)
                        np.testing.assert_allclose(numeric, tensor_grad[index], rtol=0.02, atol=0.001, err_msg=name)

    def test_decoupled_head_dim_bf16_nf4_packing_and_vendor_parity(self):
        configs = (
            dict(CONFIG, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=64, intermediate_size=192, num_hidden_layers=3, vocab_size=64,
                 max_position_embeddings=64, initializer_range=0.03),
            dict(CONFIG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                 head_dim=128, intermediate_size=192, num_hidden_layers=3, vocab_size=64,
                 max_position_embeddings=64, initializer_range=0.03),
            dict(CONFIG, hidden_size=256, num_attention_heads=2, num_key_value_heads=1,
                 head_dim=64, intermediate_size=384, num_hidden_layers=3, vocab_size=64,
                 max_position_embeddings=64, initializer_range=0.03),
        )
        tokens = np.arange(32, dtype=np.int32).reshape(1, 32) % 64
        labels = np.roll(tokens, -1, axis=1)
        labels[0, -1] = -100
        positions = np.array([[index % 16 for index in range(32)]], dtype=np.int32)
        documents = np.array([[index // 16 for index in range(32)]], dtype=np.int32)
        generator = np.random.default_rng(29)

        for model_config in configs:
            with self.subTest(hidden=model_config["hidden_size"], head_dim=model_config["head_dim"]):
                with tempfile.TemporaryDirectory() as folder:
                    base_dir = Path(folder)
                    with Decoder(model_config, 1, 32, seed=7) as base_model:
                        base_model.export(base_dir, model_config, "decoupled")
                    loaded = json.loads((base_dir / "config.json").read_text(encoding="utf8"))
                    with Decoder(loaded, 1, 32, base=base_dir, rank=4, alpha=8, targets="all",
                                 graph=False, seed=11, lr=0.0005, wd=0.0) as reference:
                        initial_lora = {}
                        for name in reference.names:
                            tensor = reference.read(name)
                            if ".lora_B." in name:
                                tensor = generator.standard_normal(tensor.shape, dtype=np.float32) * np.float32(0.03)
                                reference.write(name, tensor)
                            initial_lora[name] = tensor
                        ref_loss = reference.run(tokens, labels)

                    estimate = plan(loaded, 1, 32, 4, targets="all")
                    self.assertEqual(estimate["trainable"], reference.count)

                    variants = (
                        dict(bf16=True, flash=True, nf4=False, checkpoint_layers=3, backend="native", graph=False, packed=False),
                        dict(bf16=True, flash=True, nf4=True, checkpoint_layers=3, backend="native", graph=False, packed=False),
                        dict(bf16=True, flash=True, nf4=True, checkpoint_layers=1, backend="native", graph=True, packed=False),
                        dict(bf16=True, flash=True, nf4=True, checkpoint_layers=3, backend="native", graph=True, packed=True),
                        dict(bf16=True, flash=True, nf4=True, checkpoint_layers=3, backend="auto", graph=False, packed=False),
                    )
                    for variant in variants:
                        packed_mode = variant["packed"]
                        storage = "bf16" if variant["checkpoint_layers"] > 0 else "gpu"
                        with Decoder(
                            loaded, 1, 32, base=base_dir, rank=4, alpha=8, targets="all",
                            seed=11, lr=0.0005, wd=0.0, activation_storage=storage,
                            checkpoint_blocks=variant["checkpoint_layers"] > 0, **variant,
                        ) as engine:
                            for name, tensor in initial_lora.items():
                                engine.write(name, tensor)
                            if variant["nf4"] and not packed_mode and variant["backend"] == "native" and not variant["graph"]:
                                engine.tune()
                            if packed_mode:
                                loss = engine.run(tokens, labels, positions=positions, documents=documents)
                                self.assertTrue(np.isfinite(loss))
                            else:
                                loss = engine.run(tokens, labels)
                                tolerance = 0.08 if variant["nf4"] else 0.03
                                self.assertAlmostEqual(loss, ref_loss, delta=tolerance)
                            if variant["nf4"] and variant["checkpoint_layers"] == 3 and variant["backend"] == "native":
                                actual_bytes = sum(engine.buffer_bytes.values())
                                self.assertLessEqual(actual_bytes, estimate["budget_bytes"])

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
