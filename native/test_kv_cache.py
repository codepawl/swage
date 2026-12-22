"""Parity, chunked prefill, architecture, and guard tests for KV-cache + fused NF4 GEMV."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

NATIVE_DIR = Path(__file__).resolve().parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

from decoder import Decoder, read_config
from generate import generate_text

LLAMA_TIED = dict(
    model_type="llama",
    tie_word_embeddings=True,
    hidden_act="silu",
    hidden_size=128,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=192,
    num_hidden_layers=3,
    vocab_size=64,
    rms_norm_eps=1e-5,
    max_position_embeddings=512,
    eos_token_id=0,
)

LLAMA_UNTIED = dict(LLAMA_TIED, tie_word_embeddings=False)

QWEN2_UNTIED = dict(
    LLAMA_UNTIED,
    model_type="qwen2",
)

QWEN3_HEAD128 = dict(
    model_type="qwen3",
    tie_word_embeddings=True,
    hidden_act="silu",
    hidden_size=256,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=384,
    num_hidden_layers=3,
    vocab_size=64,
    rms_norm_eps=1e-5,
    max_position_embeddings=512,
    eos_token_id=0,
)


class KvCacheGpuTests(unittest.TestCase):
    def assert_kv_matches_logits_at(self, config, *, length=64, prompt_len=12, decode_steps=6,
                                    bf16=False, flash=False, nf4=False, rank=0, alpha=None,
                                    targets=None, host_embeddings=False, host_layers=0,
                                    tolerance=1e-4):
        generator = np.random.default_rng(19)
        prompt = generator.integers(1, config["vocab_size"], size=prompt_len, dtype=np.int32).tolist()
        next_tokens = generator.integers(1, config["vocab_size"], size=decode_steps, dtype=np.int32).tolist()
        with Decoder(config, 1, length, rank=rank, alpha=alpha, targets=targets,
                     bf16=bf16, flash=flash, nf4=nf4,
                     checkpoint_blocks=bool(nf4 or host_layers),
                     activation_storage=("bf16" if nf4 else "gpu"),
                     host_embeddings=host_embeddings, host_layers=host_layers,
                     backend="native", graph=False, seed=7) as engine:
            # Make lora_B nonzero when rank > 0 so LoRA branches are truly exercised.
            if rank > 0:
                for name in engine.names:
                    if ".lora_B." in name:
                        shape_ref = engine.read(name)
                        engine.write(name, generator.normal(0.0, 0.05, size=shape_ref.shape).astype(np.float32))

            buffer = np.zeros((1, length), dtype=np.int32)
            buffer[0, :prompt_len] = prompt
            ref_logits = engine.logits_at(buffer, prompt_len - 1)
            kv_logits = engine.prefill(prompt)
            prefill_diff = float(np.max(np.abs(ref_logits - kv_logits)))
            self.assertLessEqual(prefill_diff, tolerance)

            cursor = prompt_len
            for token_id in next_tokens:
                buffer[0, cursor] = token_id
                ref_step = engine.logits_at(buffer, cursor)
                kv_step = engine.decode_step(token_id)
                step_diff = float(np.max(np.abs(ref_step - kv_step)))
                self.assertLessEqual(step_diff, tolerance)
                cursor += 1

    def test_fp32_llama_tied_kv_parity(self):
        self.assert_kv_matches_logits_at(LLAMA_TIED, tolerance=1e-4)

    def test_bf16_nf4_llama_untied_host_embeddings_all_targets_parity(self):
        self.assert_kv_matches_logits_at(
            LLAMA_UNTIED, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            host_embeddings=True, tolerance=5e-2,
        )

    def test_qwen2_bias_nf4_kv_parity(self):
        self.assert_kv_matches_logits_at(
            QWEN2_UNTIED, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            tolerance=5e-2,
        )

    def test_qwen3_head128_nf4_host_layers_kv_parity(self):
        self.assert_kv_matches_logits_at(
            QWEN3_HEAD128, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            host_layers=3, tolerance=5e-2,
        )

    def test_qwen3_decoupled_head_dim_kv_parity(self):
        wider_attention = dict(
            QWEN3_HEAD128, hidden_size=128, head_dim=128,
            num_attention_heads=2, num_key_value_heads=1, intermediate_size=192,
        )
        narrower_attention = dict(
            QWEN3_HEAD128, hidden_size=256, head_dim=64,
            num_attention_heads=2, num_key_value_heads=1, intermediate_size=384,
        )
        self.assert_kv_matches_logits_at(
            wider_attention, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            host_layers=3, tolerance=5e-2,
        )
        self.assert_kv_matches_logits_at(narrower_attention, tolerance=1e-4)
        self.assert_kv_matches_logits_at(
            narrower_attention, bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
            tolerance=5e-2,
        )

    def test_decode_graph_capture_toggle_and_reprefill(self):
        generator = np.random.default_rng(31)
        prompt_one = generator.integers(1, 64, size=10, dtype=np.int32).tolist()
        prompt_two = generator.integers(1, 64, size=7, dtype=np.int32).tolist()
        step_tokens = generator.integers(1, 64, size=6, dtype=np.int32).tolist()
        configs = (
            (LLAMA_TIED, dict(bf16=False, flash=False, nf4=False, rank=0), 1e-4),
            (LLAMA_UNTIED, dict(bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
                                checkpoint_blocks=True, activation_storage="bf16",
                                host_embeddings=True), 5e-2),
            (QWEN3_HEAD128, dict(bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
                                 checkpoint_blocks=True, activation_storage="bf16",
                                 host_layers=3), 5e-2),
            (dict(QWEN3_HEAD128, hidden_size=128, head_dim=128, intermediate_size=192),
             dict(bf16=True, flash=True, nf4=True, rank=4, alpha=8, targets="all",
                  checkpoint_blocks=True, activation_storage="bf16"), 5e-2),
        )
        for model_config, options, tolerance in configs:
            with self.subTest(model_type=model_config["model_type"], head_dim=model_config.get("head_dim")):
                with Decoder(model_config, 1, 64, backend="native", graph=False, seed=7, **options) as engine:
                    if options.get("rank", 0) > 0:
                        for name in engine.names:
                            if ".lora_B." in name:
                                tensor = engine.read(name)
                                engine.write(name, generator.normal(0.0, 0.05, size=tensor.shape).astype(np.float32))
                    buffer = np.zeros((1, 64), dtype=np.int32)
                    buffer[0, :len(prompt_one)] = prompt_one
                    self.assertLessEqual(float(np.max(np.abs(engine.logits_at(buffer, len(prompt_one) - 1) - engine.prefill(prompt_one)))), tolerance)
                    self.assertFalse(engine.decode_graph_active)
                    cursor = len(prompt_one)
                    for token_id in step_tokens:
                        buffer[0, cursor] = token_id
                        ref_logits = engine.logits_at(buffer, cursor)
                        kv_logits = engine.decode_step(token_id)
                        self.assertLessEqual(float(np.max(np.abs(ref_logits - kv_logits))), tolerance)
                        cursor += 1
                    self.assertTrue(engine.decode_graph_active)

                    # Reprefill with a new prompt reuses the captured graph cleanly.
                    buffer.fill(0)
                    buffer[0, :len(prompt_two)] = prompt_two
                    self.assertLessEqual(float(np.max(np.abs(engine.logits_at(buffer, len(prompt_two) - 1) - engine.prefill(prompt_two)))), tolerance)
                    cursor = len(prompt_two)
                    for token_id in step_tokens[:4]:
                        buffer[0, cursor] = token_id
                        ref_logits = engine.logits_at(buffer, cursor)
                        kv_logits = engine.decode_step(token_id)
                        self.assertLessEqual(float(np.max(np.abs(ref_logits - kv_logits))), tolerance)
                        cursor += 1
                    self.assertTrue(engine.decode_graph_active)

                    # Toggling LoRA invalidates and re-captures cleanly.
                    if options.get("rank", 0) > 0:
                        engine.set_lora_enabled(False)
                        self.assertFalse(engine.decode_graph_active)
                        engine.prefill(prompt_two)
                        for token_id in step_tokens[:3]:
                            engine.decode_step(token_id)
                        self.assertTrue(engine.decode_graph_active)

    def test_quantize_lm_head_nf4_parity_vram_cache_and_guards(self):
        generator = np.random.default_rng(43)
        prompt = generator.integers(1, 64, size=10, dtype=np.int32).tolist()
        step_tokens = generator.integers(1, 64, size=5, dtype=np.int32).tolist()
        for model_config in (LLAMA_UNTIED, QWEN2_UNTIED, QWEN3_HEAD128,
                             dict(QWEN3_HEAD128, hidden_size=128, head_dim=128, intermediate_size=192)):
            with self.subTest(model_type=model_config["model_type"], tied=model_config["tie_word_embeddings"]):
                with tempfile.TemporaryDirectory(prefix="swage-nf4-head-") as folder:
                    base_dir = Path(folder) / "base"
                    cache_dir = Path(folder) / "cache"
                    with Decoder(model_config, 1, 64, seed=5) as source_model:
                        source_model.export(base_dir, model_config, "tiny-head")
                    (base_dir / "tokenizer.json").write_text("{}", encoding="utf8")
                    loaded = read_config(base_dir)
                    common = dict(base=base_dir, rank=4, alpha=8, targets="all",
                                  bf16=True, flash=True, nf4=True,
                                  checkpoint_blocks=True, activation_storage="bf16",
                                  backend="native", graph=False, seed=9)
                    with Decoder(loaded, 1, 64, **common) as bf16_engine:
                        bf16_frozen = bf16_engine.buffer_bytes["frozen16"]
                        bf16_prefill = bf16_engine.prefill(prompt)
                    with Decoder(loaded, 1, 64, quantize_lm_head=True, nf4_cache=cache_dir, **common) as quant_engine:
                        quant_frozen = quant_engine.buffer_bytes["frozen16"]
                        if model_config["tie_word_embeddings"]:
                            self.assertLess(quant_frozen * 2, bf16_frozen)
                        else:
                            self.assertLess(quant_frozen * 4, bf16_frozen * 3)
                        buffer = np.zeros((1, 64), dtype=np.int32)
                        buffer[0, :len(prompt)] = prompt
                        ref_prefill = quant_engine.logits_at(buffer, len(prompt) - 1)
                        quant_prefill = quant_engine.prefill(prompt)
                        self.assertLessEqual(float(np.max(np.abs(ref_prefill - quant_prefill))), 5e-2)
                        self.assertEqual(int(np.argmax(bf16_prefill)), int(np.argmax(quant_prefill)))
                        cursor = len(prompt)
                        for token_id in step_tokens:
                            buffer[0, cursor] = token_id
                            ref_step = quant_engine.logits_at(buffer, cursor)
                            quant_step = quant_engine.decode_step(token_id)
                            self.assertLessEqual(float(np.max(np.abs(ref_step - quant_step))), 5e-2)
                            cursor += 1
                        self.assertTrue(quant_engine.decode_graph_active)
                        with self.assertRaisesRegex(RuntimeError, "inference"):
                            quant_engine.run(buffer, np.roll(buffer, -1, axis=1), train=True)
                    # Second load hits --nf4-cache cleanly with NF4 lm_head.
                    with Decoder(loaded, 1, 64, quantize_lm_head=True, nf4_cache=cache_dir, **common) as cached_engine:
                        self.assertEqual(cached_engine.profile["nf4_cache"], "hit")
                        cached_prefill = cached_engine.prefill(prompt)
                        np.testing.assert_allclose(cached_prefill, quant_prefill, atol=1e-4)

        with self.assertRaisesRegex(ValueError, "requires --nf4"):
            Decoder(LLAMA_UNTIED, 1, 32, quantize_lm_head=True)

    def test_chunked_prefill_over_256_tokens(self):
        self.assert_kv_matches_logits_at(
            LLAMA_TIED, length=384, prompt_len=300, decode_steps=4, tolerance=1e-4,
        )

    def test_decode_step_guards(self):
        with Decoder(LLAMA_TIED, 1, 16, backend="native", graph=False, seed=3) as engine:
            with self.assertRaises(RuntimeError):
                engine.decode_step(1)
            engine.prefill([1, 2, 3, 4])
            for _ in range(12):
                engine.decode_step(5)
            with self.assertRaises(RuntimeError):
                engine.decode_step(5)

    def test_generate_text_kv_cache_matches_logits_at_loop(self):
        with tempfile.TemporaryDirectory(prefix="swage-kv-gen-") as temp_name:
            base_dir = Path(temp_name)
            vocab = {"<eos>": 0}
            for index in range(1, 64):
                vocab[f"t{index}"] = index
            tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t1"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.decoder = decoders.Sequence([])
            tokenizer.save(str(base_dir / "tokenizer.json"))
            with Decoder(LLAMA_TIED, 1, 64, seed=11) as model:
                model.export(base_dir, LLAMA_TIED, "tiny-kv")
            report = generate_text(
                base_dir, "t2 t3 t4 t5", max_new_tokens=8, length=32,
                temperature=0.0, stop_on_eos=False,
            )
            self.assertTrue(report["kv_cache"])
            self.assertGreaterEqual(report["decode_tokens_per_second"], 0.0)
            prompt_ids = tokenizer.encode("t2 t3 t4 t5", add_special_tokens=False).ids
            loaded_config = read_config(base_dir)
            with Decoder(loaded_config, 1, 32, base=base_dir, graph=False) as ref_engine:
                sequence = list(prompt_ids)
                expected = []
                for _ in range(8):
                    array = np.zeros((1, 32), dtype=np.int32)
                    array[0, :len(sequence)] = sequence
                    next_id = int(np.argmax(ref_engine.logits_at(array, len(sequence) - 1)))
                    sequence.append(next_id)
                    expected.append(next_id)
            expected_text = tokenizer.decode(expected, skip_special_tokens=True)
            self.assertEqual(report["completion"], expected_text)

    def test_verify_step_and_kv_truncate_parity(self):
        generator = np.random.default_rng(73)
        prompt = generator.integers(1, 64, size=10, dtype=np.int32)
        extra = generator.integers(1, 64, size=12, dtype=np.int32)
        for quantize_lm_head in (False, True):
            with self.subTest(quantize_lm_head=quantize_lm_head):
                with Decoder(
                    QWEN3_HEAD128, 1, 64, seed=29, rank=4, bf16=True, flash=True,
                    nf4=True, checkpoint_blocks=True, activation_storage="bf16",
                    quantize_lm_head=quantize_lm_head,
                ) as engine:
                    engine.set_lora_enabled(False)
                    # Build reference logits using sequential decode_step.
                    engine.prefill(prompt)
                    self.assertEqual(engine.kv_len, len(prompt))
                    sequential_rows = []
                    for token in extra:
                        sequential_rows.append(engine.decode_step(int(token)))
                    sequential_logits = np.stack(sequential_rows, axis=0)

                    # Compare verify_step across m = 2, 4, 6, 8, 12 over warm-up, capture, and replay.
                    for verify_count in (2, 4, 6, 8, 12):
                        batch = extra[:verify_count]
                        for pass_index in range(3):
                            engine.kv_truncate(len(prompt))
                            self.assertEqual(engine.kv_len, len(prompt))
                            verified = engine.verify_step(batch)
                            self.assertEqual(engine.kv_len, len(prompt) + verify_count)
                            diff = float(np.max(np.abs(verified - sequential_logits[:verify_count])))
                            self.assertLess(
                                diff, 2e-2,
                                f"m={verify_count} pass={pass_index} qhead={quantize_lm_head} diff={diff}",
                            )
                            np.testing.assert_array_equal(
                                np.argmax(verified, axis=-1),
                                np.argmax(sequential_logits[:verify_count], axis=-1),
                            )

                    # Validate O(1) rollback matches a clean continuation.
                    rejected_tail = generator.integers(1, 64, size=5, dtype=np.int32)
                    replacement = generator.integers(1, 64, size=4, dtype=np.int32)
                    engine.kv_truncate(len(prompt))
                    engine.verify_step(rejected_tail)
                    engine.kv_truncate(len(prompt) + 2)
                    self.assertEqual(engine.kv_len, len(prompt) + 2)
                    rollback_logits = engine.verify_step(replacement)

                    engine.prefill(np.concatenate([prompt, rejected_tail[:2]]))
                    clean_logits = np.stack([engine.decode_step(int(tok)) for tok in replacement], axis=0)
                    rollback_diff = float(np.max(np.abs(rollback_logits - clean_logits)))
                    self.assertLess(rollback_diff, 2e-2)
                    np.testing.assert_array_equal(
                        np.argmax(rollback_logits, axis=-1),
                        np.argmax(clean_logits, axis=-1),
                    )
                    with self.assertRaises(RuntimeError):
                        engine.kv_truncate(engine.kv_len + 1)

    def test_marlin_repack_prefill_decode_verify_parity(self):
        # All projections in QWEN3_HEAD128 satisfy rows % 8 == 0 and cols % 128 == 0.
        generator = np.random.default_rng(91)
        prompt = generator.integers(1, 64, size=14, dtype=np.int32)
        extra = generator.integers(1, 64, size=12, dtype=np.int32)
        with Decoder(
            QWEN3_HEAD128, 1, 64, seed=41, rank=4, bf16=True, flash=True,
            nf4=True, checkpoint_blocks=True, activation_storage="bf16",
            quantize_lm_head=True,
        ) as engine:
            engine.set_lora_enabled(False)
            ref_prefill = engine.prefill(prompt)
            ref_steps = np.stack([engine.decode_step(int(tok)) for tok in extra], axis=0)

            # Trigger in-place Marlin 8x128 repacking via verify_step.
            engine.kv_truncate(len(prompt))
            for verify_count in (2, 4, 6, 8, 12):
                engine.kv_truncate(len(prompt))
                verified = engine.verify_step(extra[:verify_count])
                self.assertLess(float(np.max(np.abs(verified - ref_steps[:verify_count]))), 2e-2)
                np.testing.assert_array_equal(
                    np.argmax(verified, axis=-1),
                    np.argmax(ref_steps[:verify_count], axis=-1),
                )

            # Verify expand_marlin (prefill) and gemv_marlin (decode_step) after repack.
            marlin_prefill = engine.prefill(prompt)
            self.assertLess(float(np.max(np.abs(marlin_prefill - ref_prefill))), 2e-2)
            np.testing.assert_equal(int(np.argmax(marlin_prefill)), int(np.argmax(ref_prefill)))
            marlin_steps = np.stack([engine.decode_step(int(tok)) for tok in extra], axis=0)
            self.assertLess(float(np.max(np.abs(marlin_steps - ref_steps))), 2e-2)
            np.testing.assert_array_equal(
                np.argmax(marlin_steps, axis=-1),
                np.argmax(ref_steps, axis=-1),
            )


if __name__ == "__main__":
    unittest.main()
