"""Unit tests for automatic SHA-256-verified CUDA runtime fetching."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import zipfile

NATIVE_DIR = Path(__file__).resolve().parent
if str(NATIVE_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_DIR))

import cuda_runtime


def _build_wheel_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries:
            archive.writestr(name, payload)
    return buffer.getvalue()


def _start_mock_pypi(metadata_factory, wheel_path: str, wheel_bytes: bytes):
    state = {"hits": 0}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            if self.path == wheel_path:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(wheel_bytes)))
                self.end_headers()
                self.wfile.write(wheel_bytes)
                return
            body = json.dumps(metadata_factory(endpoint)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format_text, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    endpoint = f"http://127.0.0.1:{port}"
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker, endpoint, state


class TestCudaRuntime(unittest.TestCase):
    def test_detect_runtime_requirement_windows_and_linux(self):
        win_req = cuda_runtime.detect_runtime_requirement_from_bytes(
            b"MZ...\0CUBLAS64_13.DLL\0cublasLt64_13.dll\0",
            is_windows=True,
        )
        self.assertEqual(
            win_req,
            cuda_runtime.RuntimeRequirement(13, ("cublasLt64_13.dll", "cublas64_13.dll")),
        )

        win12_req = cuda_runtime.detect_runtime_requirement_from_bytes(
            b"MZ...\0cublas64_12.dll\0cudart64_12.dll\0",
            is_windows=True,
        )
        self.assertEqual(
            win12_req,
            cuda_runtime.RuntimeRequirement(
                12, ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")
            ),
        )

        linux_req = cuda_runtime.detect_runtime_requirement_from_bytes(
            b"\x7fELF\0libcublas.so.12\0libcublasLt.so.12\0",
            is_windows=False,
        )
        self.assertEqual(
            linux_req,
            cuda_runtime.RuntimeRequirement(12, ("libcublasLt.so.12", "libcublas.so.12")),
        )

        self.assertIsNone(
            cuda_runtime.detect_runtime_requirement_from_bytes(b"plain text", is_windows=True)
        )

    def test_select_pypi_wheel_uses_numeric_version_and_skips_yanked(self):
        digest = "a" * 64
        metadata = {
            "releases": {
                "12.9.2.10": [{
                    "filename": "nvidia_cublas-12.9.2.10-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/12.whl",
                    "yanked": False,
                    "digests": {"sha256": digest},
                }],
                "13.8.0.4": [{
                    "filename": "nvidia_cublas-13.8.0.4-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_8.whl",
                    "yanked": False,
                    "digests": {"sha256": digest},
                }],
                "13.11.0.59": [
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-manylinux_2_27_x86_64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_linux.whl",
                        "yanked": False,
                        "digests": {"sha256": digest},
                    },
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-manylinux_2_27_aarch64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_arm.whl",
                        "yanked": False,
                        "digests": {"sha256": digest},
                    },
                    {
                        "filename": "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.invalid/13_11_win.whl",
                        "yanked": False,
                        "digests": {"sha256": digest},
                    },
                ],
                "13.12.0.1": [{
                    "filename": "nvidia_cublas-13.12.0.1-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_12_yanked.whl",
                    "yanked": True,
                    "digests": {"sha256": digest},
                }],
                "13.13.0rc1": [{
                    "filename": "nvidia_cublas-13.13.0rc1-py3-none-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.invalid/13_13_rc.whl",
                    "yanked": False,
                    "digests": {"sha256": digest},
                }],
            }
        }
        win_wheel = cuda_runtime.select_pypi_wheel(metadata, is_windows=True, expected_major=13)
        self.assertEqual(win_wheel.version, "13.11.0.59")
        self.assertTrue(win_wheel.filename.endswith("win_amd64.whl"))

        linux_wheel = cuda_runtime.select_pypi_wheel(metadata, is_windows=False, expected_major=13)
        self.assertEqual(linux_wheel.version, "13.11.0.59")
        self.assertIn("manylinux_2_27_x86_64", linux_wheel.filename)

    def test_download_extract_and_cache_hit_via_mock_pypi(self):
        wheel_bytes = _build_wheel_bytes([
            ("nvidia/cu13/bin/x86_64/cublas64_13.dll", b"fake-cublas-13"),
            ("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", b"fake-cublaslt-13"),
            ("nvidia/cu13/README.txt", b"should-not-be-extracted"),
        ])
        wheel_sha = hashlib.sha256(wheel_bytes).hexdigest()
        wheel_name = "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl"
        wheel_path = f"/packages/{wheel_name}"

        def _metadata(endpoint):
            return {
                "releases": {
                    "13.11.0.59": [{
                        "filename": wheel_name,
                        "packagetype": "bdist_wheel",
                        "url": f"{endpoint}{wheel_path}",
                        "yanked": False,
                        "size": len(wheel_bytes),
                        "digests": {"sha256": wheel_sha},
                    }]
                }
            }

        server, worker, endpoint, state = _start_mock_pypi(_metadata, wheel_path, wheel_bytes)
        try:
            with tempfile.TemporaryDirectory() as tmp_name:
                cache_dir = Path(tmp_name)
                requirement = cuda_runtime.RuntimeRequirement(
                    13, ("cublasLt64_13.dll", "cublas64_13.dll")
                )
                resolved = cuda_runtime.ensure_cuda_runtime_in_dir(
                    requirement, cache_dir=cache_dir, endpoint=endpoint, is_windows=True
                )
                self.assertEqual(resolved, cache_dir)
                self.assertEqual((cache_dir / "cublas64_13.dll").read_bytes(), b"fake-cublas-13")
                self.assertEqual((cache_dir / "cublasLt64_13.dll").read_bytes(), b"fake-cublaslt-13")
                self.assertFalse((cache_dir / "README.txt").exists())
                self.assertFalse((cache_dir / f"{wheel_name}.tmp").exists())
                self.assertEqual(state["hits"], 2)

                cached = cuda_runtime.ensure_cuda_runtime_in_dir(
                    requirement, cache_dir=cache_dir, endpoint="http://127.0.0.1:9", is_windows=True
                )
                self.assertEqual(cached, cache_dir)
                self.assertEqual(state["hits"], 2)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)

    def test_rejects_corrupted_sha256_and_deletes_temp_wheel(self):
        wheel_bytes = _build_wheel_bytes([
            ("nvidia/cu13/bin/x86_64/cublas64_13.dll", b"corrupt-payload"),
            ("nvidia/cu13/bin/x86_64/cublasLt64_13.dll", b"corrupt-lt"),
        ])
        wheel_name = "nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl"
        wheel_path = f"/packages/{wheel_name}"

        def _metadata(endpoint):
            return {
                "releases": {
                    "13.11.0.59": [{
                        "filename": wheel_name,
                        "packagetype": "bdist_wheel",
                        "url": f"{endpoint}{wheel_path}",
                        "yanked": False,
                        "size": len(wheel_bytes),
                        "digests": {"sha256": "0" * 64},
                    }]
                }
            }

        server, worker, endpoint, _ = _start_mock_pypi(_metadata, wheel_path, wheel_bytes)
        try:
            with tempfile.TemporaryDirectory() as tmp_name:
                cache_dir = Path(tmp_name)
                requirement = cuda_runtime.RuntimeRequirement(
                    13, ("cublasLt64_13.dll", "cublas64_13.dll")
                )
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    cuda_runtime.ensure_cuda_runtime_in_dir(
                        requirement, cache_dir=cache_dir, endpoint=endpoint, is_windows=True
                    )
                self.assertFalse((cache_dir / f"{wheel_name}.tmp").exists())
                self.assertFalse((cache_dir / "cublas64_13.dll").exists())
                self.assertFalse((cache_dir / "cublasLt64_13.dll").exists())
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
