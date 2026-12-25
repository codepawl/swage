"""Unit and live smoke tests for the swage-ai Python package."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import pathlib
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

import swage_ai
from swage_ai import binary as binary_module
from swage_ai import client as client_module


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class SwageAiUnitTests(unittest.TestCase):
    def test_parse_checksum_and_verify_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = pathlib.Path(temp_dir) / "sample.zip"
            sample.write_bytes(b"swage-test-payload")
            expected = hashlib.sha256(b"swage-test-payload").hexdigest()
            sums_text = f"{expected} *swage-windows-x64.zip\n"
            parsed = binary_module.parse_checksum(sums_text, "swage-windows-x64.zip")
            self.assertEqual(parsed, expected)
            binary_module.verify_sha256(sample, expected)
            with self.assertRaises(RuntimeError):
                binary_module.verify_sha256(sample, "0" * 64)

    def test_download_release_verifies_checksum_and_extracts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            serve_dir = root / "release"
            serve_dir.mkdir()
            asset_name = binary_module._platform_asset()
            archive_path = serve_dir / asset_name
            exe_name = binary_module._executable_name()
            lib_name = binary_module._native_lib_name()
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(f"bundle/{exe_name}", b"fake-binary")
                archive.writestr(f"bundle/{lib_name}", b"fake-library")
            digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            (serve_dir / "SHA256SUMS.txt").write_text(f"{digest}  {asset_name}\n", encoding="utf-8")

            handler = functools.partial(_QuietHandler, directory=str(serve_dir))
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                destination = root / "installed"
                with mock.patch.dict("os.environ", {"SWAGE_RELEASE_BASE": f"http://127.0.0.1:{port}"}):
                    with mock.patch.object(binary_module, "_platform_asset", return_value="swage-windows-x64.zip"):
                        if asset_name != "swage-windows-x64.zip":
                            archive_path.rename(serve_dir / "swage-windows-x64.zip")
                            (serve_dir / "SHA256SUMS.txt").write_text(
                                f"{digest}  swage-windows-x64.zip\n", encoding="utf-8"
                            )
                        extracted = binary_module.download_release(
                            version="0.8.0", destination_dir=destination
                        )
                self.assertTrue(extracted.is_file())
                self.assertTrue((destination / lib_name).is_file())

                bad_dest = root / "installed-bad"
                (serve_dir / "SHA256SUMS.txt").write_text(
                    f"{'a' * 64}  swage-windows-x64.zip\n", encoding="utf-8"
                )
                with mock.patch.dict("os.environ", {"SWAGE_RELEASE_BASE": f"http://127.0.0.1:{port}"}):
                    with mock.patch.object(binary_module, "_platform_asset", return_value="swage-windows-x64.zip"):
                        with self.assertRaises(RuntimeError):
                            binary_module.download_release(version="0.8.0", destination_dir=bad_dest)
            finally:
                server.shutdown()
                server.server_close()

    def test_detects_python_shim_to_prevent_recursion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            shim = pathlib.Path(temp_dir) / ("swage.exe" if binary_module.os.name == "nt" else "swage")
            if binary_module.os.name == "nt":
                shim.write_bytes(b"MZ" + b"0" * 64 + b"import swage_ai.cli")
            else:
                shim.write_bytes(b"#!/usr/bin/env python3\nimport swage_ai.cli\n")
            self.assertTrue(binary_module._is_python_wrapper_script(shim))

    def test_server_command_and_url_formatting(self) -> None:
        server = swage_ai.Server(
            "Qwen/Qwen3.5-4B",
            host="127.0.0.1",
            port=19191,
            speculative="mtp",
            no_think=True,
            no_ui=True,
            prefix_cache_slots=4,
            max_batch_size=2,
            api_key="local-key",
        )
        command = server.build_command(pathlib.Path("swage.exe"))
        self.assertEqual(server.base_url, "http://127.0.0.1:19191/v1")
        self.assertIn("serve", command)
        self.assertIn("--speculative", command)
        self.assertIn("mtp", command)
        self.assertIn("--no-think", command)
        self.assertIn("--no-ui", command)
        self.assertIn("--api-key", command)
        self.assertIn("local-key", command)

    def test_client_plan_and_generate_argument_building(self) -> None:
        captured: list[list[str]] = []

        def fake_run(args: list[str], **_kwargs: object) -> mock.MagicMock:
            captured.append(list(args))
            completed = mock.MagicMock()
            completed.returncode = 0
            completed.stdout = json.dumps({"ok": True, "text": "391"})
            completed.stderr = ""
            return completed

        with mock.patch.object(client_module, "resolve_binary", return_value=pathlib.Path("swage.exe")):
            with mock.patch.object(client_module, "resolve_native_lib", return_value=None):
                with mock.patch.object(client_module, "run", side_effect=fake_run):
                    plan_result = swage_ai.plan("Qwen/Qwen2.5-7B", length=8192, rank=4, fit=True)
                    gen_result = swage_ai.generate(
                        "Qwen/Qwen3.5-4B",
                        "17 * 23",
                        speculative="mtp",
                        quantize_lm_head=True,
                        max_new_tokens=16,
                    )
        self.assertTrue(plan_result["ok"])
        self.assertEqual(gen_result["text"], "391")
        self.assertIn("--fit", captured[0])
        self.assertIn("--json", captured[0])
        self.assertIn("--quantize-lm-head", captured[1])
        self.assertIn("mtp", captured[1])

    def test_live_doctor_and_plan(self) -> None:
        report = swage_ai.doctor()
        self.assertTrue(report.get("ok"), report)
        self.assertFalse(report.get("torch_imported"))
        self.assertFalse(report.get("python_runtime"))

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = pathlib.Path(temp_dir) / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "model_type": "llama",
                        "tie_word_embeddings": True,
                        "hidden_act": "silu",
                        "hidden_size": 128,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "intermediate_size": 256,
                        "num_hidden_layers": 3,
                        "vocab_size": 64,
                        "rms_norm_eps": 1e-5,
                        "max_position_embeddings": 64,
                    }
                ),
                encoding="utf-8",
            )
            plan_report = swage_ai.plan(temp_dir, length=32, rank=4, vram_gb=12, ram_gb=32)
            self.assertTrue(plan_report.get("fits"), plan_report)
            self.assertIn("estimated_bytes", plan_report)


if __name__ == "__main__":
    unittest.main()
