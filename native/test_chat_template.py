"""Verify chat template detection, multi-turn assistant-only masking, DPO chat, and generate --chat."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from tokenizers import Tokenizer

from chat_template import (
    detect_chat_template,
    encode_chat_dpo_pair,
    encode_chat_prompt,
    encode_chat_sft,
    resolve_eos_tokens,
    turn_stop_token_id,
)
from decoder import Decoder
from generate import generate_text
from test_lora_targets import FLASH_CONFIG
from train_lm import fit, parser


def _write_word_tokenizer(directory, extra_special=()):
    vocab = {}
    next_id = 0
    for token in [
        "<unk>", "<s>", "</s>", "System:", "User:", "Assistant:", "hi", "hello", "bye",
        "ok", "yes", "no", "be", "brief", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",
    ]:
        vocab[token] = next_id
        next_id += 1
    added = []
    for token in extra_special:
        vocab[token] = next_id
        added.append({
            "id": next_id,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
        next_id += 1
    tok_path = Path(directory) / "tokenizer.json"
    tok_path.write_text(json.dumps({
        "version": "1.0",
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
        "pre_tokenizer": {"type": "Whitespace"},
        "added_tokens": added,
    }), encoding="utf8")
    return Tokenizer.from_file(str(tok_path))


class ChatTemplateConfigTests(unittest.TestCase):
    def test_auto_detection_for_chatml_llama3_llama2_and_plain(self):
        with tempfile.TemporaryDirectory() as root:
            chatml_dir = Path(root) / "chatml"
            chatml_dir.mkdir()
            chatml_tok = _write_word_tokenizer(chatml_dir, ["<|im_start|>", "<|im_end|>"])
            self.assertEqual(detect_chat_template(chatml_dir, {"model_type": "llama"}, chatml_tok), "chatml")

            llama3_dir = Path(root) / "llama3"
            llama3_dir.mkdir()
            llama3_tok = _write_word_tokenizer(
                llama3_dir, ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
            )
            self.assertEqual(detect_chat_template(llama3_dir, {"model_type": "llama"}, llama3_tok), "llama3")

            llama2_dir = Path(root) / "llama2"
            llama2_dir.mkdir()
            llama2_tok = _write_word_tokenizer(llama2_dir)
            (llama2_dir / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "[INST] {{ message }} [/INST]"}), encoding="utf8"
            )
            self.assertEqual(detect_chat_template(llama2_dir, {"model_type": "llama"}, llama2_tok), "llama2")

            plain_dir = Path(root) / "plain"
            plain_dir.mkdir()
            plain_tok = _write_word_tokenizer(plain_dir)
            self.assertEqual(detect_chat_template(plain_dir, {"model_type": "llama"}, plain_tok), "plain")
            self.assertEqual(detect_chat_template(plain_dir, {"model_type": "qwen2"}, plain_tok), "chatml")

    def test_multiturn_sft_masks_system_and_user_only_supervises_assistant(self):
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
            {"role": "assistant", "content": "ok"},
        ]
        with tempfile.TemporaryDirectory() as root:
            chatml_tok = _write_word_tokenizer(root, ["<|im_start|>", "<|im_end|>"])
            im_end = chatml_tok.token_to_id("<|im_end|>")
            hello_id = chatml_tok.token_to_id("hello")
            ok_id = chatml_tok.token_to_id("ok")
            inputs, labels = encode_chat_sft(messages, chatml_tok, 2, "chatml", 64, 1)
            self.assertEqual(len(inputs), len(labels))
            self.assertEqual([label for label in labels if label != -100], [hello_id, im_end, ok_id, im_end])

            llama3_tok = _write_word_tokenizer(
                root, ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
            )
            eot_id = llama3_tok.token_to_id("<|eot_id|>")
            _, l3_labels = encode_chat_sft(messages, llama3_tok, 2, "llama3", 64, 1)
            self.assertEqual([label for label in l3_labels if label != -100], [hello_id, eot_id, ok_id, eot_id])

            plain_tok = _write_word_tokenizer(root)
            _, l2_labels = encode_chat_sft(messages, plain_tok, 2, "llama2", 64, 1)
            self.assertEqual([label for label in l2_labels if label != -100], [hello_id, 2, ok_id, 2])
            _, plain_labels = encode_chat_sft(messages, plain_tok, 2, "plain", 64, 1)
            self.assertEqual([label for label in plain_labels if label != -100], [hello_id, 2, ok_id, 2])

    def test_chat_dpo_messages_and_list_prompt_formats(self):
        with tempfile.TemporaryDirectory() as root:
            chatml_tok = _write_word_tokenizer(root, ["<|im_start|>", "<|im_end|>"])
            im_end = chatml_tok.token_to_id("<|im_end|>")
            yes_id = chatml_tok.token_to_id("yes")
            no_id = chatml_tok.token_to_id("no")
            chosen, rejected = encode_chat_dpo_pair(
                [{"role": "user", "content": "hi"}],
                "yes",
                [{"role": "assistant", "content": "no"}],
                chatml_tok, 2, "chatml", 32, 1,
            )
            self.assertEqual([label for label in chosen[1] if label != -100], [yes_id, im_end])
            self.assertEqual([label for label in rejected[1] if label != -100], [no_id, im_end])

    def test_llama3_list_eos_token_id_and_oversized_error(self):
        self.assertEqual(resolve_eos_tokens({"vocab_size": 100, "eos_token_id": 2}), [2])
        self.assertEqual(
            resolve_eos_tokens({"vocab_size": 200000, "eos_token_id": [128001, 128009, 128001]}),
            [128001, 128009],
        )
        with self.assertRaises(ValueError):
            resolve_eos_tokens({"vocab_size": 10, "eos_token_id": [12]})
        with tempfile.TemporaryDirectory() as root:
            chatml_tok = _write_word_tokenizer(root, ["<|im_start|>", "<|im_end|>"])
            with self.assertRaisesRegex(ValueError, "--length "):
                encode_chat_sft(
                    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                    chatml_tok, 2, "chatml", 2, 1,
                )

    def test_chat_prompt_and_stop_token_detection(self):
        with tempfile.TemporaryDirectory() as root:
            chatml_tok = _write_word_tokenizer(root, ["<|im_start|>", "<|im_end|>"])
            im_end = chatml_tok.token_to_id("<|im_end|>")
            prompt_ids = encode_chat_prompt(
                [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
                chatml_tok, 2, "chatml",
            )
            self.assertGreater(len(prompt_ids), 2)
            self.assertEqual(turn_stop_token_id("chatml", chatml_tok), im_end)


class ChatTemplateGpuTests(unittest.TestCase):
    def _make_chat_base(self, root):
        base_dir = Path(root) / "base"
        base_dir.mkdir()
        _write_word_tokenizer(base_dir, ["<|im_start|>", "<|im_end|>"])
        config = dict(FLASH_CONFIG, num_hidden_layers=2, vocab_size=32, eos_token_id=2)
        with Decoder(config, 1, 16, seed=9) as model:
            model.export(base_dir, config, "tiny-chat")
        return base_dir

    def test_chat_messages_sft_packed_and_generate_chat_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir = self._make_chat_base(root)
            train_path = Path(root) / "chat_train.jsonl"
            valid_path = Path(root) / "chat_valid.jsonl"
            rows = [
                {"messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]},
                {"messages": [
                    {"role": "user", "content": "bye"},
                    {"role": "assistant", "content": "ok"},
                ]},
            ]
            train_path.write_text("\n".join(json.dumps(item) for item in rows * 2) + "\n", encoding="utf8")
            valid_path.write_text("\n".join(json.dumps(item) for item in rows[:1]) + "\n", encoding="utf8")
            run_dir = Path(root) / "sft-chat"
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args([
                    str(base_dir), str(train_path), str(valid_path), str(run_dir),
                    "--nf4", "--rank", "4", "--targets", "all", "--length", "32",
                    "--batch", "1", "--lr", "0.01", "--backend", "native",
                    "--activation-storage", "bf16", "--checkpoint-blocks",
                    "--no-kernel-cache", "--pack", "--epochs", "1",
                ]))
            report = generate_text(
                base_dir, "hi", adapter=run_dir / "best",
                max_new_tokens=4, length=32, nf4=True, bf16=True, flash=True,
                backend="native", chat=True, system="be brief",
            )
            self.assertTrue(report["ok"])
            self.assertGreater(report["prompt_tokens"], 2)

    def test_chat_messages_dpo_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            base_dir = self._make_chat_base(root)
            train_path = Path(root) / "dpo_chat_train.jsonl"
            valid_path = Path(root) / "dpo_chat_valid.jsonl"
            row = {
                "messages": [{"role": "user", "content": "hi"}],
                "chosen": "yes",
                "rejected": "no",
            }
            train_path.write_text("\n".join([json.dumps(row)] * 4) + "\n", encoding="utf8")
            valid_path.write_text(json.dumps(row) + "\n", encoding="utf8")
            run_dir = Path(root) / "dpo-chat"
            with redirect_stdout(io.StringIO()):
                fit(parser().parse_args([
                    str(base_dir), str(train_path), str(valid_path), str(run_dir),
                    "--dpo", "--beta", "0.1", "--nf4", "--rank", "4", "--targets", "all",
                    "--length", "32", "--batch", "1", "--lr", "0.02", "--backend", "native",
                    "--activation-storage", "bf16", "--checkpoint-blocks",
                    "--no-kernel-cache", "--epochs", "2",
                ]))
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf8"))
            self.assertGreater(metrics[-1]["valid_margin"], 0.0)
            self.assertEqual(metrics[-1]["valid_reward_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
