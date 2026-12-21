"""Offline mock-HTTP tests for direct HuggingFace Hub downloading and caching."""
from contextlib import redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from hub import download_model, fetch_config, is_repo_id, resolve_model


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


class MockHubState:
    def __init__(self, repos):
        self.repos = repos
        self.requests = []
        self.auth_headers = []
        self.required_token = None


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format_text, *args):
            return

        def do_GET(self):
            state.requests.append(self.path)
            state.auth_headers.append(self.headers.get("Authorization"))
            if state.required_token and self.headers.get("Authorization") != f"Bearer {state.required_token}":
                self.send_response(401)
                self.end_headers()
                return
            parts = self.path.strip("/").split("/")
            if len(parts) == 6 and parts[:2] == ["api", "models"] and parts[4] == "revision":
                repo_id = f"{parts[2]}/{parts[3]}"
                repo = state.repos.get(repo_id)
                if not repo:
                    self.send_response(404)
                    self.end_headers()
                    return
                siblings = []
                for name, content in repo["files"].items():
                    override = repo.get("overrides", {}).get(name, {})
                    entry = {"rfilename": name, "size": len(content)}
                    if override.get("lfs", False):
                        entry["lfs"] = {
                            "sha256": override.get("sha256", sha256_hex(content)),
                            "size": override.get("size", len(content)),
                        }
                    siblings.append(entry)
                body = json.dumps({"sha": repo["sha"], "siblings": siblings}).encode("utf8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if len(parts) == 5 and parts[2] == "resolve":
                repo_id = f"{parts[0]}/{parts[1]}"
                filename = parts[4]
                repo = state.repos.get(repo_id)
                if not repo or filename not in repo["files"]:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = repo["files"][filename]
                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes=") and range_header.endswith("-"):
                    start = int(range_header[6:-1])
                    if start >= len(data):
                        self.send_response(416)
                        self.end_headers()
                        return
                    sliced = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(sliced)))
                    self.end_headers()
                    self.wfile.write(sliced)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

    return Handler


class HubTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        config_bytes = json.dumps({
            "model_type": "llama", "tie_word_embeddings": True, "hidden_act": "silu",
            "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": 256, "num_hidden_layers": 3, "vocab_size": 64,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 64, "eos_token_id": 0,
        }).encode("utf8")
        tokenizer_bytes = b"{}"
        self.single_bytes = b"safetensors-single-payload"
        self.shard_one = b"shard-one-data"
        self.shard_two = b"shard-two-data"
        index_bytes = json.dumps({
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }
        }).encode("utf8")
        bad_index = json.dumps({"weight_map": {"a": "../escape.safetensors"}}).encode("utf8")
        self.state = MockHubState({
            "org/single": {
                "sha": "a" * 40,
                "files": {
                    "config.json": config_bytes,
                    "tokenizer.json": tokenizer_bytes,
                    "model.safetensors": self.single_bytes,
                },
                "overrides": {"model.safetensors": {"lfs": True}},
            },
            "org/sharded": {
                "sha": "b" * 40,
                "files": {
                    "config.json": config_bytes,
                    "tokenizer.json": tokenizer_bytes,
                    "model.safetensors.index.json": index_bytes,
                    "model-00001-of-00002.safetensors": self.shard_one,
                    "model-00002-of-00002.safetensors": self.shard_two,
                    "pytorch_model.bin": b"ignore-me",
                },
            },
            "org/badhash": {
                "sha": "c" * 40,
                "files": {
                    "config.json": config_bytes,
                    "tokenizer.json": tokenizer_bytes,
                    "model.safetensors": self.single_bytes,
                },
                "overrides": {"model.safetensors": {"lfs": True, "sha256": "0" * 64}},
            },
            "org/traversal": {
                "sha": "d" * 40,
                "files": {
                    "config.json": config_bytes,
                    "tokenizer.json": tokenizer_bytes,
                    "model.safetensors.index.json": bad_index,
                },
            },
        })
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.state))
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.env_patch = patch.dict(os.environ, {"HF_ENDPOINT": self.endpoint, "HF_HUB_OFFLINE": "0"})
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def test_is_repo_id(self):
        self.assertTrue(is_repo_id("Qwen/Qwen2.5-7B"))
        self.assertFalse(is_repo_id("./Qwen/Qwen2.5-7B"))
        self.assertFalse(is_repo_id("C:\\models\\qwen"))
        self.assertFalse(is_repo_id("just-one-segment"))
        self.assertFalse(is_repo_id("a/b/c"))
        existing = self.root / "org" / "local"
        existing.mkdir(parents=True)
        previous_dir = os.getcwd()
        os.chdir(self.root)
        try:
            self.assertFalse(is_repo_id("org/local"))
        finally:
            os.chdir(previous_dir)

    def test_single_shard_download_and_cache_and_offline(self):
        cache_dir = self.root / "cache"
        first = download_model("org/single", cache_dir=cache_dir)
        self.assertFalse(first["cached"])
        self.assertEqual(first["revision"], "a" * 40)
        self.assertEqual((Path(first["path"]) / "model.safetensors").read_bytes(), self.single_bytes)
        request_count = len(self.state.requests)
        second = download_model("org/single", cache_dir=cache_dir)
        self.assertTrue(second["cached"])
        resolve_requests = [item for item in self.state.requests[request_count:] if "/resolve/" in item]
        self.assertEqual(resolve_requests, [])
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            offline = download_model("org/single", cache_dir=cache_dir)
            self.assertTrue(offline["cached"])
            with self.assertRaisesRegex(RuntimeError, "HF_HUB_OFFLINE"):
                download_model("org/sharded", cache_dir=cache_dir)

    def test_sharded_ignores_pytorch_bin(self):
        cache_dir = self.root / "cache"
        result = download_model("org/sharded", cache_dir=cache_dir)
        downloaded = set(result["files"])
        self.assertIn("model-00001-of-00002.safetensors", downloaded)
        self.assertIn("model-00002-of-00002.safetensors", downloaded)
        self.assertNotIn("pytorch_model.bin", downloaded)

    def test_checksum_mismatch_and_traversal_rejected(self):
        cache_dir = self.root / "cache"
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            download_model("org/badhash", cache_dir=cache_dir)
        part_files = list(cache_dir.rglob("*.part"))
        self.assertEqual(part_files, [])
        with self.assertRaisesRegex(ValueError, "Unsafe repository filename"):
            download_model("org/traversal", cache_dir=cache_dir)

    def test_range_resume_and_bearer_auth(self):
        self.state.required_token = "secret-token"
        cache_dir = self.root / "cache"
        target_dir = cache_dir / "org--single" / ("a" * 40)
        target_dir.mkdir(parents=True)
        (target_dir / "model.safetensors.part").write_bytes(self.single_bytes[:10])
        with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
            download_model("org/single", cache_dir=cache_dir)
        with patch.dict(os.environ, {"HF_TOKEN": "secret-token"}):
            result = download_model("org/single", cache_dir=cache_dir)
        self.assertEqual((Path(result["path"]) / "model.safetensors").read_bytes(), self.single_bytes)
        self.assertTrue(all(header == "Bearer secret-token" for header in self.state.auth_headers[-4:]))

    def test_fetch_config_does_not_download_weights(self):
        cache_dir = self.root / "cache"
        config = fetch_config("org/sharded", cache_dir=cache_dir)
        self.assertEqual(config["hidden_size"], 128)
        self.assertFalse(any("safetensors" in item for item in self.state.requests))

    def test_resolve_model_accepts_windows_path_repo_id(self):
        cache_dir = self.root / "cache"
        local_path, repo_id, revision = resolve_model(Path("org/single"), cache_dir=cache_dir)
        self.assertEqual(repo_id, "org/single")
        self.assertEqual(revision, "a" * 40)
        self.assertTrue((local_path / "model.safetensors").is_file())

    def test_train_lm_accepts_mock_hub_repo_id(self):
        from decoder import Decoder
        from train_lm import fit, parser
        from test_lora_targets import FLASH_CONFIG
        import json as json_module

        local_base = self.root / "real_base"
        local_base.mkdir()
        vocab = {f"w{index}": index for index in range(FLASH_CONFIG["vocab_size"])}
        tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="w0"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.save(str(local_base / "tokenizer.json"))
        with Decoder(FLASH_CONFIG, 1, 16, seed=7) as base_model:
            base_model.export(local_base, FLASH_CONFIG, "tiny-hub")
        self.state.repos["org/tiny-model"] = {
            "sha": "e" * 40,
            "files": {
                name: (local_base / name).read_bytes()
                for name in ("config.json", "tokenizer.json", "model.safetensors")
            },
        }
        train_path = self.root / "train.jsonl"
        valid_path = self.root / "valid.jsonl"
        rows = [json_module.dumps({"text": " ".join(f"w{(offset + j) % 60 + 1}" for j in range(12))})
                for offset in range(4)]
        train_path.write_text("\n".join(rows[:2]) + "\n", encoding="utf8")
        valid_path.write_text("\n".join(rows[2:]) + "\n", encoding="utf8")
        output_dir = self.root / "run"
        cache_dir = self.root / "cache"
        with redirect_stdout(io.StringIO()):
            fit(parser().parse_args([
                "org/tiny-model", str(train_path), str(valid_path), str(output_dir),
                "--cache-dir", str(cache_dir), "--rank", "4", "--targets", "all",
                "--length", "16", "--batch", "1", "--lr", "0.0005", "--epochs", "1",
            ]))
        meta = json_module.loads((output_dir / "best/adapter_config.json").read_text(encoding="utf8"))
        self.assertEqual(meta["base_model_name_or_path"], "org/tiny-model")
        self.assertEqual(len(meta["target_modules"]), 7)


if __name__ == "__main__":
    unittest.main()
