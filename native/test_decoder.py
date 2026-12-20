"""Numerical and state tests in a standalone environment."""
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

from decoder import Decoder, read_config, shape, weight_files, _lib
from train_lm import batches, checkpoint, fit, parser, records, restore
from kernel_cache import KernelCache
from quality import metrics

CFG = dict(model_type="llama", tie_word_embeddings=True, hidden_act="silu",
           hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
           intermediate_size=25, num_hidden_layers=2, vocab_size=37, rms_norm_eps=1e-5,
           max_position_embeddings=32, rope_theta=10000., initializer_range=0.12, eos_token_id=0)


class SharedBudgetTests(unittest.TestCase):
    def test_only_sustained_shared_usage_stops_a_worker(self):
        from compare_sdpa import SharedBudget
        mib = 1 << 20
        for reset in (None, mib, 0):
            budget = SharedBudget(1)
            self.assertFalse(budget.exceeded(0, 2*mib))
            self.assertFalse(budget.exceeded(9, reset))
            self.assertFalse(budget.exceeded(10, 2*mib))
            self.assertFalse(budget.exceeded(19, 2*mib))
            self.assertTrue(budget.exceeded(20, 2*mib))
        disabled = SharedBudget(0)
        self.assertFalse(disabled.exceeded(0, mib))
        self.assertFalse(disabled.exceeded(11, mib))


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 2, 1, 4, 6], [0, 2, 7, 8, 9]])
        self.y = np.array([[2, 1, 4, -100, -100], [-100, 7, 8, 9, 0]])

    def test_gradient(self):
        # All trainable tensors, including the embedding used twice. Compare the
        # largest first-moment entries against central finite differences.
        with Decoder(CFG, 2, 5, graph=False) as model:
            state = {name: model.read(name) for name in model.names}
            model.run(self.x, self.y)
            g = model.read(-1) * 10
            for name, w in state.items():
                model.write(name, w)
            offset = 0
            for name, w in state.items():
                grad = g[offset:offset + w.size]
                idx = np.argmax(np.abs(grad))
                offset += w.size
                p = w.copy()
                p.flat[idx] += 0.001
                model.write(name, p)
                hi = model.run(self.x, self.y, train=False)
                p.flat[idx] -= 0.002
                model.write(name, p)
                lo = model.run(self.x, self.y, train=False)
                model.write(name, w)
                np.testing.assert_allclose((hi - lo) / 0.002, grad[idx], rtol=0.015,
                                           atol=0.0005, err_msg=name)

    def test_masking(self):
        with Decoder(CFG, 2, 5) as model:
            y = np.full_like(self.y, -100)
            y[0, 1] = 7
            expected = model.run(self.x, y, train=False)
            x = self.x.copy()
            x[0, 2:] = 13
            x[1] = 14
            self.assertEqual(model.run(x, y, train=False), expected)
            self.assertEqual(model.step, 0)
            for invalid in (np.full_like(y, -100), y - 1, y.astype(float)):
                with self.assertRaises(ValueError):
                    model.run(x, invalid)
        with self.assertRaises(ValueError):
            shape(dict(CFG, rope_scaling={"type": "linear"}), 2, 5, 0)

    def test_lora_and_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            with Decoder(CFG, 2, 5) as base:
                base.export(path, CFG, "tiny")
            cfg = read_config(path)
            args = dict(rank=3, base=path, lr=0.002)
            with Decoder(cfg, 2, 5, **args) as model:
                frozen = model.read("model.embed_tokens.weight")
                key = "model.layers.0.self_attn.q_proj.lora_A.weight"
                init = model.read(key)
                for _ in range(3):
                    model.run(self.x, self.y)
                self.assertFalse(np.array_equal(model.read(key), init))
                np.testing.assert_array_equal(model.read("model.embed_tokens.weight"), frozen)
                checkpoint(path / "state", model, "test", [])
                model.export(path / "tuned", cfg, "tiny")
                expected = model.run(self.x, self.y, train=False)
                model.run(self.x, self.y)
                latest = model.read(-1)
            with Decoder(cfg, 2, 5, adapter=path / "tuned/adapter_model.safetensors", **args) as model:
                self.assertEqual(model.run(self.x, self.y, train=False), expected)
            with Decoder(cfg, 2, 5, step=3, **args) as model:
                restore(path / "state", model)
                model.run(self.x, self.y)
                np.testing.assert_array_equal(model.read(-1), latest)

    def test_flash_recomputes_causal_gradients(self):
        # Two GQA heads, a non-tile boundary, masked rows and a real replay.
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, initializer_range=0.025)
        rng = np.random.default_rng(47)
        for bf16, rank in [(False, 0), (True, 0), (True, 4)]:
            with Decoder(cfg, 2, 19, bf16=bf16, rank=rank) as dense, \
                 Decoder(cfg, 2, 19, bf16=bf16, rank=rank, flash=True) as flash:
                if rank:
                    # Tuning must leave the parameters, moments and step unchanged.
                    params = [flash.read(k) for k in flash.names]
                    flash.tune()
                    self.assertEqual(flash.step, 0)
                    for k, p in zip(flash.names, params):
                        np.testing.assert_array_equal(flash.read(k), p)
                    self.assertFalse(flash.read(-1).any())
                for i in range(3):
                    x = rng.integers(0, cfg["vocab_size"], (2, 19))
                    y = np.roll(x, -1, axis=1)
                    y[:, :i] = -100
                    y[1, 13:] = -100
                    lhs = dense.run(x, y)
                    rhs = flash.run(x, y)
                    self.assertLess(abs(lhs-rhs), 0.003 if bf16 else 1e-5)
                    actual, expected = flash.read(-1), dense.read(-1)
                    self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),
                                    0.03 if bf16 else 0.0003)

    def test_qwen_flash_and_chunk_tail(self):
        # Two sequences cross the 256-row output boundary. The final row
        # and all targets in the first chunk except one are masked.
        cfg = dict(CFG, model_type="qwen2", hidden_size=256, num_attention_heads=2,
                   num_key_value_heads=1, intermediate_size=384, max_position_embeddings=512,
                   initializer_range=0.023, sliding_window=512, use_sliding_window=False)
        rng = np.random.default_rng(93)
        x = rng.integers(0, 37, (2, 143))
        y = np.full_like(x, -100)
        y[0, 31], y[1, 113:-1] = 17, x[1, 114:]
        for rank in (0, 4):
            opts = dict(bf16=True, rank=rank)
            with Decoder(cfg, 2, 143, **opts) as dense, \
                 Decoder(cfg, 2, 143, flash=True, checkpoint_blocks=True, **opts) as flash:
                for key in ("q", "k", "v"):
                    name = f"model.layers.0.self_attn.{key}_proj.bias"
                    b = rng.normal(0, 0.1, size=dense.read(name).shape)
                    dense.write(name, b)
                    flash.write(name, b)
                for _ in range(3):
                    expected, logits = dense.run(x, y, last_logits=True)
                    actual, tail = flash.run(x, y, last_logits=True)
                    self.assertLess(abs(expected-actual), 0.012)
                    np.testing.assert_allclose(tail, logits, atol=0.04)
                    g = dense.read(-1)
                    self.assertLess(np.linalg.norm(flash.read(-1)-g)/np.linalg.norm(g), 0.05)

    def test_attention_budget_respects_explicit_caps(self):
        from decoder import attention_budget
        dims = (1, 8192, 3584, 28, 4, 18944, 152064, 4, 28)
        self.assertEqual(attention_budget(None, dims, True, True), 592)
        self.assertEqual(attention_budget(None, dims, True, False), 256)
        self.assertEqual(attention_budget(None, dims, False, True), 256)
        for cap in (0, 256, 400, 1024):
            self.assertEqual(attention_budget(cap, dims, True, True), cap)
        for cap in (-1, 2**31, True, 2.0):
            with self.assertRaises(ValueError):
                attention_budget(cap, dims, True, True)

    def test_sdpa_selection_limits(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, max_position_embeddings=256)
        opts = dict(rank=4, bf16=True, flash=True)
        with Decoder(cfg, 1, 127, workspace_mib=0, **opts) as model:
            self.assertEqual(model.attention["selected"], "native")
            self.assertTrue(model.attention["candidates"]["cutlass"]["skipped"])
            self.assertEqual(model.step, 0)
            self.assertFalse(model.read(-1).any())
        for bad in [dict(backend="unknown"), dict(workspace_mib=-1), dict(backend="cudnn")]:
            with self.assertRaises(ValueError):
                Decoder(cfg, 1, 2, **bad)
        with self.assertRaises(RuntimeError):
            Decoder(cfg, 1, 127, backend="cutlass", **opts)

    def test_vendor_sdpa_replay_and_grouped_gradients(self):
        if not _lib().lm_has_vendor():
            self.skipTest("Build with -Vendor for cuDNN and CUTLASS")
        rng = np.random.default_rng(97)
        for backend in ("cudnn", "cutlass"):
            for width, kv, checkpoint in [(64, 4, False), (128, 1, True)]:
                with self.subTest(backend=backend, width=width):
                    cfg = dict(CFG, hidden_size=4*width, num_attention_heads=4,
                               num_key_value_heads=kv, intermediate_size=512,
                               max_position_embeddings=512, initializer_range=0.012)
                    opts = dict(rank=4, bf16=True, flash=True, checkpoint_blocks=checkpoint)
                    with Decoder(cfg, 2, 256, backend="native", **opts) as ref, \
                         Decoder(cfg, 2, 256, backend=backend, **opts) as model:
                        info = model.attention
                        self.assertEqual(info["selected"], backend)
                        self.assertLess(info["candidates"][backend]["relative_l2"], 0.04)
                        self.assertEqual(model.step, 0)
                        for _ in range(3):
                            x = rng.integers(0, 37, (2, 256))
                            y = np.roll(x, -1, axis=1)
                            y[:, :19] = -100
                            self.assertLess(abs(model.run(x, y)-ref.run(x, y)), 0.012)
                            g = ref.read(-1)
                            self.assertLess(np.linalg.norm(g-model.read(-1))/np.linalg.norm(g), 0.05)

    def test_chunked_head_matches_single_slice(self):
        cfg = dict(CFG, max_position_embeddings=512)
        x = np.random.default_rng(15).integers(0, 37, (1, 149))
        y = np.roll(x, -1, axis=1)
        y[:, :120] = -100
        xx, yy = np.tile(x, (2, 1)), np.tile(y, (2, 1))
        yy[0] = -100
        opts = dict(rank=4, bf16=True, lr=0.002)
        with Decoder(cfg, 1, 149, **opts) as single, Decoder(cfg, 2, 149, **opts) as chunked:
            for train in (False, True, True, True):
                loss, tail = single.run(x, y, train=train, last_logits=True)
                result, logits = chunked.run(xx, yy, train=train, last_logits=True)
                np.testing.assert_allclose(result, loss, atol=1e-4)
                np.testing.assert_allclose(logits, tail, atol=0.001)
                np.testing.assert_allclose(chunked.read(-1), single.read(-1), atol=1e-5)
                self.assertEqual(chunked.step, single.step)

    def test_local_shards(self):
        from safetensors.numpy import save_file
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "config.json").write_text(json.dumps(CFG), encoding="utf8")
            with Decoder(CFG, 2, 5) as model:
                state = {k: model.read(k) for k in model.names}
                expected = model.run(self.x, self.y, train=False)
            index = base / "model.safetensors.index.json"
            mapping = {k: f"part{i%2}.safetensors" for i, k in enumerate(state)}
            for name in set(mapping.values()):
                save_file({k: v for k, v in state.items() if mapping[k] == name}, base / name)
            index.write_text(json.dumps({"weight_map": mapping}), encoding="utf8")
            with Decoder(CFG, 2, 5, base=base) as model:
                self.assertEqual(model.run(self.x, self.y, train=False), expected)
            mapping["model.norm.weight"] = "../outside.safetensors"
            index.write_text(json.dumps({"weight_map": mapping}), encoding="utf8")
            with self.assertRaises(ValueError):
                weight_files(base)

    def test_mapped_weights_and_nonfinite_guard(self):
        import ml_dtypes
        from safetensors.numpy import save_file
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "config.json").write_text(json.dumps(CFG), encoding="utf8")
            with Decoder(CFG, 2, 5) as model:
                weights = {k: model.read(k).astype(ml_dtypes.bfloat16) for k in model.names}
            path = base / "model.safetensors"
            save_file(weights, path)
            with Decoder(CFG, 2, 5, rank=2, base=base, bf16=True) as mapped:
                for k, v in weights.items():
                    np.testing.assert_array_equal(mapped.read(k), v.astype(np.float32))
                loss, logits = mapped.run(self.x, self.y, train=False, last_logits=True)
                value, selected = mapped.run(self.x, self.y, train=False, score_slice=(2, 3))
                self.assertEqual(loss, value)
                np.testing.assert_array_equal(selected[-1], logits[2:5])
                with self.assertRaises(ValueError):
                    mapped.run(self.x, self.y, score_slice=(0, 3))
            weights["model.embed_tokens.weight"][0, 0] = np.nan
            save_file(weights, path)
            with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
                Decoder(CFG, 2, 5, rank=2, base=base, bf16=True)

    def test_validation_metrics(self):
        row = metrics([0, 1, 2, 2], [0, 0, 2, 2])
        self.assertEqual(row["accuracy"], 0.75)
        self.assertEqual(row["confusion"], [[1, 0, 0], [1, 0, 0], [0, 0, 2]])
        self.assertEqual(row["f1"][1], 0)
        self.assertAlmostEqual(row["macro_f1"], (2/3 + 1)/3)

    def test_cache_keys_and_bad_hints(self):
        with tempfile.TemporaryDirectory() as folder:
            def open_cache(gpu=1, shape=128, graph=False, versions=9):
                return KernelCache(folder, [gpu], [shape], graph, [versions], __file__)

            cache = open_cache()
            cache.save(1, [[1, 128, 128, 0]])
            self.assertEqual(open_cache().status, "hit")
            for other in [open_cache(gpu=2), open_cache(shape=256), open_cache(graph=True),
                          open_cache(versions=10)]:
                self.assertEqual(other.status, "miss")
            for bad in [[[1, 128, 128, 12]], [[0, -1, 128, 0]], [[False, 128, 128, 0]]]:
                cache.save(1, bad)
                self.assertEqual(open_cache().status, "invalid")
                self.assertEqual(open_cache().projections, [])

    def test_kernel_cache(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, max_position_embeddings=512, initializer_range=0.02)
        rng = np.random.default_rng(419)
        with tempfile.TemporaryDirectory() as folder:
            opts = dict(rank=4, bf16=True, flash=True, checkpoint_blocks=True, kernel_cache=folder)
            x = rng.integers(0, 37, (1, 320))
            y = np.roll(x, -1, axis=1)
            with Decoder(cfg, 1, 320, **opts) as model:
                self.assertEqual(model.profile["cache"], "miss")
                model.tune()
                backend = model.attention["selected"]
                losses = [model.run(x, y) for _ in range(3)]
                moments = model.read(-1)
            path, = Path(folder).glob("*.json")
            with Decoder(cfg, 1, 320, **opts) as model:
                self.assertEqual(model.profile["cache"], "hit")
                self.assertEqual(model.attention["selected"], backend)
                if _lib().lm_has_vendor():
                    self.assertTrue(model.profile["attention_reused"])
                model.tune()
                self.assertGreater(model.profile["projections_reused"], 0)
                self.assertFalse(model.read(-1).any())
                np.testing.assert_allclose([model.run(x, y) for _ in range(3)], losses, atol=1e-4)
                np.testing.assert_allclose(model.read(-1), moments, atol=1e-5)
            with Decoder(cfg, 1, 321, **opts) as changed:
                self.assertEqual(changed.profile["cache"], "miss")
            path.write_text("{broken", encoding="utf8")
            with Decoder(cfg, 1, 320, **opts) as repaired:
                self.assertEqual(repaired.profile["cache"], "invalid")
                self.assertFalse(repaired.profile["attention_reused"])
            self.assertIn("attention", json.loads(path.read_bytes()))

    def test_untied_head(self):
        with Decoder(dict(CFG, tie_word_embeddings=False), 2, 5) as model:
            table = model.read("model.embed_tokens.weight")
            head = model.read("lm_head.weight")
            self.assertFalse(np.array_equal(table, head))
            for _ in range(2):
                model.run(self.x, self.y)
            # Token 36 never occurs in the inputs. Only its output row has a
            # gradient, even after reuse of the gradient buffer.
            self.assertFalse(model.read(-1)[:table.size].reshape(table.shape)[36].any())
            self.assertTrue(model.read(-1)[-head.size:].reshape(head.shape)[36].any())

    def test_block_checkpointing(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, initializer_range=0.025, num_hidden_layers=3)
        for rank, flash in [(0, False), (3, True)]:
            opts = dict(rank=rank, flash=flash, bf16=bool(rank))
            with Decoder(cfg, 2, 5, **opts) as saved:
                # Compare checkpointing with the same attention math on both paths.
                backend = saved.attention["selected"] if flash else "native"
                with Decoder(cfg, 2, 5, checkpoint_blocks=True, backend=backend, **opts) as recomputed:
                    if flash:
                        self.assertEqual(recomputed.attention["selected"], backend)
                    for _ in range(3):
                        self.assertAlmostEqual(saved.run(self.x, self.y), recomputed.run(self.x, self.y), places=5)
                    for key in (*saved.names, -1, -2):
                        np.testing.assert_allclose(saved.read(key), recomputed.read(key),
                                                   atol=2e-6, rtol=1e-4, err_msg=str(key))

    def test_fused_lora_vs_merged_projection(self):
        # Use nonzero B so both LoRA branches contribute on the first step.
        cfg = dict(CFG, model_type="qwen2")
        rng = np.random.default_rng(99)
        with Decoder(cfg, 2, 5, rank=3, checkpoint_blocks=True) as lora, Decoder(cfg, 2, 5) as dense:
            weights = {}
            for name in lora.names:
                if ".lora_B." in name:
                    lora.write(name, rng.normal(0, 0.05, lora.read(name).shape))
                weights[name] = lora.read(name)
            for name in dense.names:
                w = lora.read(name)
                prefix = name.removesuffix("weight")
                if prefix+"lora_A.weight" in weights:
                    w += weights[prefix+"lora_B.weight"] @ weights[prefix+"lora_A.weight"]
                dense.write(name, w)
            self.assertAlmostEqual(lora.run(self.x, self.y), dense.run(self.x, self.y), places=5)
            moments, offset, expected = dense.read(-1), 0, []
            for name in dense.names:
                w = dense.read(name)
                g = moments[offset:offset+w.size].reshape(w.shape)
                offset += w.size
                prefix = name.removesuffix("weight")
                if prefix+"lora_A.weight" in weights:
                    expected.extend([(weights[prefix+"lora_B.weight"].T @ g).ravel(),
                                     (g @ weights[prefix+"lora_A.weight"].T).ravel()])
            np.testing.assert_allclose(lora.read(-1), np.concatenate(expected), rtol=1e-4, atol=1e-7)

    def test_offloaded_replay(self):
        rng = np.random.default_rng(108)
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=512, initializer_range=0.02, num_hidden_layers=5,
                   max_position_embeddings=512)
        opts = dict(rank=4, bf16=True, flash=True, backend="native")
        with self.assertRaises(ValueError):
            Decoder(cfg, 1, 2, activation_storage="host", **opts)
        for graph in (False, True):
            with Decoder(cfg, 1, 263, graph=graph, **opts) as ref, \
                 Decoder(cfg, 1, 263, graph=graph, checkpoint_blocks=True,
                         activation_storage="host", **opts) as model:
                size = 263*128*4
                self.assertEqual(model.buffer_bytes["pinned_host"], 4*size)
                self.assertEqual(model.buffer_bytes["boundaries"], 2*size)
                self.assertEqual(ref.buffer_bytes["pinned_host"], 0)
                for train in (True, True, False, True):
                    x = rng.integers(0, 37, (1, 263))
                    y = np.roll(x, -1, axis=1)
                    y[:, :31] = -100
                    loss, tail = ref.run(x, y, train=train, last_logits=True)
                    actual, logits = model.run(x, y, train=train, last_logits=True)
                    self.assertEqual(actual, loss)
                    np.testing.assert_array_equal(logits, tail)
                    for key in (*ref.names, -1, -2):
                        np.testing.assert_array_equal(model.read(key), ref.read(key))
                # Exercise the wide down projection with a small head buffer.
                if not graph:
                    self.assertGreaterEqual(model.tune(), 0)

    def test_offloaded_bf16_residuals(self):
        config = dict(CFG, model_type="qwen2", hidden_size=128, num_attention_heads=2,
                   num_key_value_heads=1, intermediate_size=512, initializer_range=.02,
                   num_hidden_layers=5, max_position_embeddings=512, tie_word_embeddings=False)
        options = dict(rank=4, bf16=True, flash=True, backend="native",
                       checkpoint_blocks=True, nf4=True, host_embeddings=True)
        with self.assertRaisesRegex(ValueError, "three blocks"):
            Decoder(dict(config, num_hidden_layers=2), 1, 16, activation_storage="bf16-host", **options)
        rng = np.random.default_rng(1234)
        for graph in (False, True):
            with (Decoder(config, 1, 263, graph=graph, activation_storage="bf16", **options) as resident,
                  Decoder(config, 1, 263, graph=graph, activation_storage="bf16-host", **options) as offload):
                size = 2 * 263 * 128
                self.assertEqual(offload.buffer_bytes["pinned_host"], 4*size)
                self.assertEqual(offload.buffer_bytes["boundaries"], 2*size)
                self.assertEqual(resident.buffer_bytes["boundaries"], 5*size)
                for train in (True, True, False, True):
                    inputs = rng.integers(0, 37, (1, 263))
                    labels = np.roll(inputs, -1, axis=1)
                    labels[:, :31] = -100
                    expected, logits = resident.run(inputs, labels, train=train, last_logits=True)
                    actual, tail = offload.run(inputs, labels, train=train, last_logits=True)
                    self.assertEqual(actual, expected)
                    np.testing.assert_array_equal(tail, logits)
                group = [(inputs, labels), (inputs[:, ::-1], labels[:, ::-1])]
                self.assertEqual(resident.update(group), offload.update(group))
                for key in (*resident.names, -1, -2):
                    np.testing.assert_array_equal(resident.read(key), offload.read(key))

    def test_prefetched_nf4_matches_resident(self):
        config = dict(CFG, model_type="qwen2", hidden_size=128, num_attention_heads=2,
                      num_key_value_heads=1, intermediate_size=512, initializer_range=.02,
                      num_hidden_layers=5, max_position_embeddings=512, tie_word_embeddings=False)
        options = dict(rank=4, bf16=True, flash=True, backend="native", checkpoint_blocks=True,
                       nf4=True, host_embeddings=True)
        for layers in (-1, 1, 2, 6):
            with self.assertRaisesRegex(ValueError, "host layers"):
                Decoder(config, 1, 16, host_layers=layers, **options)
        with self.assertRaisesRegex(ValueError, "Async copies"):
            Decoder(config, 1, 16, async_checkpoints=True, **options)
        rng = np.random.default_rng(17)
        for graph, layers, storage in [(False, 3, "host"), (True, 4, "bf16-host"), (True, 5, "bf16-host")]:
            with (Decoder(config, 1, 263, graph=graph, activation_storage=storage, **options) as resident,
                  Decoder(config, 1, 263, graph=graph, activation_storage=storage, host_layers=layers,
                          async_checkpoints=True, **options) as streamed):
                buffers = resident.buffer_bytes
                block = buffers["nf4_codes"]//5
                self.assertEqual(streamed.buffer_bytes["nf4_codes"], block*(7-layers))
                self.assertEqual(streamed.buffer_bytes["pinned_codes"], block*layers)
                self.assertEqual(streamed.buffer_bytes["pinned_host"], buffers["pinned_host"]//4*3)
                payload = np.empty(buffers["nf4_codes"] + buffers["nf4_absmax"], np.uint8)
                other = np.empty_like(payload)
                resident._packed_transfer(payload, True)
                streamed._packed_transfer(other, True)
                np.testing.assert_array_equal(payload, other)
                streamed._packed_transfer(payload, False)
                for name in reversed(list(streamed._spec)):
                    np.testing.assert_array_equal(resident.read(name), streamed.read(name), err_msg=name)
                for train in (False, True, True, False, True):
                    inputs = rng.integers(0, 37, (1, 263))
                    labels = np.roll(inputs, -1, axis=1)
                    expected, logits = resident.run(inputs, labels, train=train, last_logits=True)
                    actual, tail = streamed.run(inputs, labels, train=train, last_logits=True)
                    self.assertEqual(expected, actual)
                    np.testing.assert_array_equal(tail, logits)
                group = [(inputs, labels), (inputs[:, ::-1], labels[:, ::-1])]
                self.assertEqual(resident.update(group), streamed.update(group))
                for key in (*resident.names, -1, -2):
                    np.testing.assert_array_equal(resident.read(key), streamed.read(key))

    def test_compact_residuals(self):
        cfg = dict(CFG, model_type="qwen2", hidden_size=128, num_attention_heads=2,
                   num_key_value_heads=1, intermediate_size=512, initializer_range=0.02,
                   num_hidden_layers=5, max_position_embeddings=512)
        opts = dict(rank=4, bf16=True, flash=True, checkpoint_blocks=True, backend="native")
        with self.assertRaises(ValueError):
            Decoder(cfg, 1, 2, activation_storage="bad", **opts)
        rng = np.random.default_rng(20)
        with Decoder(cfg, 1, 265, **opts) as ref, \
             Decoder(cfg, 1, 265, activation_storage="bf16", **opts) as model:
            self.assertEqual(model.buffer_bytes["pinned_host"], 0)
            self.assertEqual(model.buffer_bytes["boundaries"]*2, ref.buffer_bytes["boundaries"])
            for _ in range(4):
                x = rng.integers(0, 37, (1, 265))
                y = np.roll(x, -1, axis=1)
                y[:, :33] = -100
                self.assertLess(abs(model.run(x, y)-ref.run(x, y)), 0.01)
                grad = ref.read(-1)
                self.assertLess(np.linalg.norm(model.read(-1)-grad)/np.linalg.norm(grad), 0.04)

    def test_activation_storage_resume(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, initializer_range=0.02, num_hidden_layers=3)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp) / "base"
            with Decoder(cfg, 1, 8) as engine:
                engine.export(base, cfg, "tiny")
            tok = Tokenizer(WordLevel({"<eos>": 0, "a": 1, "b": 2}))
            tok.pre_tokenizer = Whitespace()
            tok.save(str(base / "tokenizer.json"))
            data = Path(tmp) / "words.jsonl"
            data.write_text('{"text":"a b a"}\n', encoding="utf8")
            run = Path(tmp) / "adapter"
            args = [str(base), str(data), str(data), str(run), "--length", "8", "--rank", "4",
                    "--bf16", "--flash", "--checkpoint-blocks", "--backend", "native", "--no-kernel-cache"]
            fit(parser().parse_args(args))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                fit(parser().parse_args(args + ["--resume", "--nf4", "--epochs", "2"]))
            args += ["--resume", "--epochs", "2", "--activation-storage"]
            with self.assertRaisesRegex(ValueError, "settings changed"):
                fit(parser().parse_args(args + ["bf16"]))
            fit(parser().parse_args(args + ["host"]))
            rows = json.loads((run / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual([row["activation_storage"] for row in rows], ["gpu", "host"])
            self.assertEqual(rows[-1]["step"], 2)
            compact_run = Path(tmp) / "compact"
            compact_args = args[:3] + [str(compact_run)] + args[4:-4]
            fit(parser().parse_args(compact_args + ["--activation-storage", "bf16"]))
            fit(parser().parse_args(compact_args + ["--activation-storage", "bf16-host", "--resume", "--epochs", "2"]))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                fit(parser().parse_args(compact_args + ["--activation-storage", "host", "--resume", "--epochs", "3"]))
            nf_run = Path(tmp) / "nf4"
            nf_args = [str(base), str(data), str(data), str(nf_run), "--length", "8", "--rank", "4",
                       "--nf4", "--backend", "native", "--no-kernel-cache"]
            fit(parser().parse_args(nf_args + ["--workspace-mib", "123"]))
            with self.assertRaisesRegex(ValueError, "settings changed"):
                fit(parser().parse_args(nf_args + ["--resume", "--epochs", "2", "--workspace-mib", "256"]))
            fit(parser().parse_args(nf_args + ["--resume", "--epochs", "2"]))
            metrics = json.loads((nf_run / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual([r["nf4_count"] for r in metrics], [21, 21])
            self.assertEqual(metrics[-1]["step"], 2)
            with Decoder(read_config(base), 1, 8, rank=4, base=base, nf4=True, bf16=True, flash=True, backend="native",
                         adapter=nf_run / "best/adapter_model.safetensors") as decoder:
                self.assertEqual(decoder.nf4_count, 21)
            streamed_run = Path(tmp) / "streamed"
            streamed_args = [*nf_args[:3], str(streamed_run), *nf_args[4:], "--checkpoint-blocks",
                             "--nf4-cache", str(Path(tmp)/"packed"), "--activation-storage"]
            fit(parser().parse_args(streamed_args + ["bf16-host", "--async-checkpoints", "--host-layers", "3"]))
            fit(parser().parse_args(streamed_args + ["bf16", "--resume", "--epochs", "2"]))
            history = json.loads((streamed_run / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual([row["host_layers"] for row in history], [3, 0])
            self.assertEqual([row["async_checkpoints"] for row in history], [True, False])
            self.assertEqual(history[-1]["step"], 2)
            self.assertEqual(len(list((Path(tmp)/"packed").glob("*.nf4"))), 1)

    def test_nf4_gate_resume(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, max_position_embeddings=256, initializer_range=0.02)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base, data, run = (Path(tmp) / name for name in ("base", "words.jsonl", "adapter"))
            with Decoder(cfg, 1, 8) as engine:
                engine.export(base, cfg, "tiny")
            tok = Tokenizer(WordLevel({"<eos>": 0, "a": 1, "b": 2}))
            tok.pre_tokenizer = Whitespace()
            tok.save(str(base / "tokenizer.json"))
            data.write_text('{"text":"a b a"}\n', encoding="utf8")
            args = [str(base), str(data), str(data), str(run), "--length", "192", "--batch", "1",
                    "--rank", "4", "--nf4", "--backend", "native", "--no-kernel-cache"]
            gate = ["--experimental-gate", "192"]
            with self.assertRaisesRegex(ValueError, "Experimental gate"):
                fit(parser().parse_args(args + gate + ["--host-embeddings"]))
            self.assertFalse(run.exists())
            if not hasattr(_lib(), "lm_fused_gate"):
                with self.assertRaisesRegex(RuntimeError, "ExperimentalNF4"):
                    fit(parser().parse_args(args + gate))
                self.assertFalse(run.exists())
                return
            fit(parser().parse_args(args + gate))
            args += ["--resume", "--epochs", "2"]
            with self.assertRaisesRegex(ValueError, "settings changed"):
                fit(parser().parse_args(args))
            fit(parser().parse_args(args + gate))
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf8"))
            self.assertEqual([r["experimental_gate"] for r in metrics], [192, 192])
            self.assertEqual(metrics[-1]["step"], 2)

    def test_nf4_gate_guards(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, max_position_embeddings=256)
        for tile, length in [(192, 64), (64, 48), (0.1, 192)]:
            with self.subTest(tile=tile), self.assertRaisesRegex(ValueError, "Experimental gate"):
                Decoder(cfg, 1, length, rank=4, nf4=True, flash=True, bf16=True, experimental_gate=tile)

    def test_nf4_host_embeddings(self):
        cfg = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, initializer_range=.02, num_hidden_layers=3)
        opts = dict(rank=4, nf4=True, bf16=True, flash=True, backend="native", checkpoint_blocks=True)
        with self.assertRaisesRegex(ValueError, "untied"):
            Decoder(cfg, 2, 5, host_embeddings=True, **opts)
        cfg["tie_word_embeddings"] = False
        table = "model.embed_tokens.weight"
        with (Decoder(cfg, 2, 5, host_embeddings=True, **opts) as host,
              Decoder(cfg, 2, 5, **opts) as gpu):
            self.assertEqual(2*host.buffer_bytes["frozen16"], gpu.buffer_bytes["frozen16"])
            self.assertEqual(host.buffer_bytes["embedding_host"], (cfg["vocab_size"]+10)*128*2)
            np.testing.assert_array_equal(host.read(table), gpu.read(table))
            for i in range(3):
                x = (self.x+i) % cfg["vocab_size"]
                self.assertEqual(host.run(x, self.y), gpu.run(x, self.y))
                np.testing.assert_array_equal(host.read(-1), gpu.read(-1))
            bad = host.read(table)
            bad[-1, -1] = np.inf
            with self.assertRaisesRegex(RuntimeError, "Nonfinite host embedding"):
                host._transfer(table, bad, loading=True)

    def test_nf4_table_slices_and_reused_embedding_slots(self):
        from ml_dtypes import bfloat16
        config = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, initializer_range=.02, max_position_embeddings=2048,
                   tie_word_embeddings=False)
        opts = dict(rank=4, nf4=True, bf16=True, flash=True, backend="native", checkpoint_blocks=True)
        with (Decoder(config, 1, 769, host_embeddings=True, **opts) as host,
              Decoder(config, 1, 769, **opts) as gpu):
            self.assertEqual(host.buffer_bytes["pinned_embedding_rows"], 512*128*2)
            for name in ("model.embed_tokens.weight", "lm_head.weight"):
                table = gpu.read(name).astype(bfloat16).reshape(-1)
                index = host._index[name]

                def send(offset, values):
                    return host._lib.lm_table_slice(host._handle(), index, values.ctypes.data, offset, values.size)

                self.assertIn(b"Invalid", send(1, table))
                self.assertIsNone(send(0, table[:7]))
                self.assertIn(b"Out of order", send(8, table[8:]))
                with self.assertRaisesRegex(RuntimeError, "missing weights"):
                    host.read(name)
                self.assertIsNone(send(7, table[7:]))
                np.testing.assert_array_equal(host.read(name), gpu.read(name))
            for i in range(3):
                x = (np.arange(769).reshape(1, -1)+i) % config["vocab_size"]
                y = (x+1) % config["vocab_size"]
                self.assertEqual(host.run(x, y), gpu.run(x, y))
                np.testing.assert_array_equal(host.read(-1), gpu.read(-1))
                np.testing.assert_array_equal(host.read(-2), gpu.read(-2))
            invalid = np.array([np.nan], dtype=bfloat16)
            self.assertIn(b"Nonfinite", host._lib.lm_table_slice(
                host._handle(), host._index["model.embed_tokens.weight"], invalid.ctypes.data, 0, 1))

    def test_nf4_short_head_matches_independent_dense_buffers(self):
        # 48 x 512 logits and BF16 gradients exactly fill 2*128*288 BF16 entries.
        for tied in (False, True):
            config = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                       intermediate_size=288, vocab_size=512, tie_word_embeddings=tied,
                       initializer_range=.02)
            options = dict(rank=4, bf16=True, flash=True, backend="native")
            with (Decoder(config, 2, 24, graph=True, nf4=True, **options) as packed,
                  Decoder(config, 2, 24, graph=False, **options) as dense):
                self.assertLess(packed.buffer_bytes["dy16"], dense.buffer_bytes["dy16"])
                for name in dense._spec:
                    dense.write(name, packed.read(name))
                for offset in range(3):
                    inputs = np.arange(48).reshape(2, 24) + offset
                    labels = inputs + 1
                    labels[:, ::3] = -100
                    for flags in (dict(train=False, score_slice=(7, 13)), dict(last_logits=True)):
                        expected, output = dense.run(inputs, labels, **flags)
                        actual, values = packed.run(inputs, labels, **flags)
                        self.assertEqual(actual, expected)
                        np.testing.assert_array_equal(values, output)
                    for key in (*packed.names, -1, -2):
                        np.testing.assert_array_equal(packed.read(key), dense.read(key))

    def test_nf4_short_head_tuning_and_fallback(self):
        for vocab, tied in ((512, True), (512, False), (520, False)):
            config = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                       intermediate_size=288, vocab_size=vocab, tie_word_embeddings=tied, initializer_range=.02)
            with Decoder(config, 2, 24, rank=4, bf16=True, flash=True, nf4=True, backend="native") as model:
                self.assertEqual(model.buffer_bytes["dy16"], 48 * (128 if vocab == 512 else vocab) * 2)
                model.tune()
                tokens = np.arange(48).reshape(2, 24)
                for _ in range(2):
                    loss, before = model.run(tokens, tokens+1, train=False, last_logits=True)
                    updated, after = model.run(tokens, tokens+1, last_logits=True)
                    self.assertEqual(loss, updated)
                    np.testing.assert_array_equal(before, after)

    def test_nf4_checkpoint_head_reuse(self):
        config = dict(CFG, model_type="qwen2", hidden_size=128, num_attention_heads=2,
                   num_key_value_heads=1, intermediate_size=768, vocab_size=256,
                   tie_word_embeddings=False, initializer_range=.02, max_position_embeddings=512)
        # 3 * 256 * vocab exactly fills the NF4 scratch. The second tile
        # holds seven tokens. Compare against independent head allocations.
        opts = dict(rank=4, bf16=True, nf4=True, flash=True, backend="native")
        rng = np.random.default_rng(217)
        for graph in (False, True):
            with (Decoder(config, 1, 263, graph=graph, **opts) as ref,
                  Decoder(config, 1, 263, graph=graph, checkpoint_blocks=True, **opts) as model):
                self.assertLess(model.buffer_bytes["dy16"], ref.buffer_bytes["dy16"])
                for train in (True, True, False, True):
                    x = rng.integers(0, 256, (1, 263))
                    y = np.roll(x, -1, axis=1)
                    y[:, :13] = -100
                    loss, tail = ref.run(x, y, train=train, last_logits=True)
                    actual, logits = model.run(x, y, train=train, last_logits=True)
                    self.assertEqual(actual, loss)
                    np.testing.assert_array_equal(logits, tail)
                    for key in (*ref.names, -1, -2):
                        np.testing.assert_array_equal(model.read(key), ref.read(key))

    def test_nf4_preserves_every_finite_bf16_scale(self):
        # One 64-value group per nonnegative finite BF16 bit pattern,
        # including zeros, subnormals and the largest finite exponent.
        config = dict(CFG, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=16320, num_hidden_layers=1)
        with Decoder(config, 1, 8, rank=4, bf16=True, flash=True, nf4=True, backend="native") as model:
            key = "model.layers.0.mlp.gate_proj.weight"
            patterns = np.arange(0x7f80, dtype=np.uint16)
            values = (patterns.astype(np.uint32) << 16).view(np.float32)
            groups = np.zeros((len(values), 64), np.float32)
            groups[:, -1] = -values
            model.write(key, groups.reshape(model._spec[key]))
            count = model.buffer_bytes["nf4_codes"]
            payload = np.empty(count + model.buffer_bytes["nf4_absmax"], np.uint8)
            model._packed_transfer(payload, True)
            scales = payload[count:].view(np.uint16)
            # Q, K, V and O precede the gate matrix in the native layout.
            begin = 128*(128+64+64+128)//64
            np.testing.assert_array_equal(scales[begin:begin+patterns.size], patterns)

    def test_nf4_cuda_and_dense_parity(self):
        from ml_dtypes import bfloat16
        levels = np.array([-1, -.696192801, -.525073051, -.394917488, -.284441382, -.184773430,
                           -.0910500363, 0, .0795802996, .160930201, .246112302, .337915242,
                           .440709829, .562617004, .722956836, 1], dtype=np.float32)
        cfg = dict(CFG, model_type="qwen2", hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
                   intermediate_size=192, tie_word_embeddings=False, initializer_range=.02)
        opts = dict(rank=4, bf16=True, flash=True, backend="native")
        with self.assertRaisesRegex(ValueError, "NF4"):
            Decoder(cfg, 2, 5, nf4=True, flash=True, bf16=True)
        with (Decoder(cfg, 2, 5, nf4=True, checkpoint_blocks=True, **opts) as packed,
              Decoder(cfg, 2, 5, graph=False, **opts) as dense):
            total = 0
            for name, size in dense._spec.items():
                w = dense.read(name)
                if name.endswith("_proj.weight"):
                    w.flat[:64] = 0
                    w.flat[64:80] = levels
                    w = w.astype(bfloat16).astype(np.float32)
                    packed.write(name, w)
                    groups = w.reshape(-1, 64)
                    scales = np.max(np.abs(groups), axis=1, keepdims=True)
                    norm = groups / np.where(scales == 0, 1, scales)
                    codes = np.argmin(np.abs(norm[:, :, None] - levels), axis=2)
                    w = (levels[codes] * scales).reshape(size).astype(bfloat16).astype(np.float32)
                    dense.write(name, w)
                    total += w.size
                np.testing.assert_array_equal(packed.read(name), w, err_msg=name)
            self.assertEqual(packed.nf4_count, 14)
            self.assertEqual(packed.buffer_bytes["nf4_codes"], total // 2)
            self.assertEqual(packed.buffer_bytes["nf4_absmax"], total // 32)
            self.assertEqual(packed.buffer_bytes["frozen16"], 4*128*cfg["vocab_size"])
            for i in range(3):
                if i == 0:
                    value, ms = packed.run(self.x, self.y, trace=True)
                    self.assertGreater(ms["nf4_expand"], 0)
                    detail = packed.projection_ms
                    total = sum(times["expand"] for phase in detail.values() for times in phase.values())
                    self.assertAlmostEqual(total, ms["nf4_expand"], delta=.001)
                    for phase in ("forward", "recompute", "backward"):
                        for op in ("q", "k", "v", "o", "gate_up", "down"):
                            if phase == "recompute" and op == "down":
                                self.assertEqual(detail[phase][op], {"expand": 0, "gemm": 0})
                            else:
                                self.assertGreater(detail[phase][op]["gemm"], 0)
                    self.assertGreater(ms["bf16_gemm"], 0)
                else:
                    value = packed.run(self.x, self.y)
                self.assertAlmostEqual(value, dense.run(self.x, self.y), places=5)
                for key in (*dense.names, -1, -2):
                    np.testing.assert_allclose(packed.read(key), dense.read(key), atol=1e-6, rtol=1e-5)
            k = "model.layers.0.self_attn.k_proj.weight"
            bad = packed.read(k)
            bad[0, 0] = np.nan
            with self.assertRaisesRegex(RuntimeError, "Nonfinite NF4"):
                packed._transfer(k, bad, loading=True)

    def test_bf16_storage_and_flash_guard(self):
        with self.assertRaises(ValueError):
            Decoder(CFG, 2, 5, flash=True)
        with Decoder(CFG, 2, 5, bf16=True, rank=2) as model:
            key = "model.embed_tokens.weight"
            initial = model.read(key)
            self.assertFalse((initial.view(np.uint32) & 0xffff).any())
            model.run(self.x, self.y)
            np.testing.assert_array_equal(initial, model.read(key))

    def test_text_and_prompt_shift(self):
        tok = Tokenizer(WordLevel({"a": 1, "b": 2, "c": 3, "d": 4}))
        tok.pre_tokenizer = Whitespace()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rows.jsonl"
            path.write_text(json.dumps({"text": "a b c d"}) + "\n" +
                            json.dumps({"prompt": "a b", "completion": "c"}), encoding="utf8")
            rows = records(path, tok, 0, 3)
            self.assertEqual(rows, [([1, 2, 3], [2, 3, 4]), ([4], [0]), ([1, 2, 3], [-100, 3, 0])])
            _, y = list(batches(rows, 2, 3, range(3)))[1]
            self.assertTrue((y[1] == -100).all())


if __name__ == "__main__":
    unittest.main()
