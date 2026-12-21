"""CPU tests for CUDA build configuration helpers in setup.py."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import setup as build_setup


class BuildConfigTests(unittest.TestCase):
    def test_parse_explicit_and_multi_arch(self):
        self.assertEqual(build_setup.parse_cuda_archs("sm_86"), ("sm_86",))
        self.assertEqual(
            build_setup.parse_cuda_archs("sm_80, sm_86, sm_80, sm_90a"),
            ("sm_80", "sm_86", "sm_90a"),
        )
        for bad in ("86", "compute_86", "sm_", "sm_86;rm -rf /", "sm_86,invalid"):
            with self.assertRaises(ValueError):
                build_setup.parse_cuda_archs(bad)

    def test_parse_auto_detect_and_fallback(self):
        with patch.object(build_setup.subprocess, "check_output", return_value="8.6\n8.9\n8.6\n"):
            self.assertEqual(build_setup.parse_cuda_archs("auto"), ("sm_86", "sm_89"))
        with patch.object(build_setup.subprocess, "check_output", side_effect=FileNotFoundError):
            self.assertEqual(build_setup.parse_cuda_archs(None), ("sm_86",))
        with patch.object(
            build_setup.subprocess,
            "check_output",
            side_effect=subprocess.SubprocessError("failed"),
        ):
            self.assertEqual(build_setup.parse_cuda_archs("auto"), ("sm_86",))

    def test_nvcc_arch_flags(self):
        self.assertEqual(
            build_setup.nvcc_arch_flags(("sm_80", "sm_90a")),
            [
                "-gencode", "arch=compute_80,code=sm_80",
                "-gencode", "arch=compute_90a,code=sm_90a",
            ],
        )

    def test_linux_cuda_link_flags(self):
        with tempfile.TemporaryDirectory() as root:
            cuda_root = Path(root)
            (cuda_root / "bin").mkdir()
            nvcc_path = cuda_root / "bin" / "nvcc"
            nvcc_path.write_text("", encoding="utf8")
            lib64 = cuda_root / "lib64"
            lib64.mkdir()
            flags = build_setup.linux_cuda_link_flags(nvcc_path)
            self.assertEqual(flags, [f"-L{lib64}", "-Xlinker", f"-rpath={lib64}"])


if __name__ == "__main__":
    unittest.main()
