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


if __name__ == "__main__":
    unittest.main()
