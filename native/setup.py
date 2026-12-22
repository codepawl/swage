"""Build a platform wheel with a private CUDA library and no tensor framework."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


MODULES = {"__init__", "cli", "train_lm", "decoder", "swage_native", "kernel_cache",
           "weight_source", "packed_cache", "memory_plan", "hub", "generate", "diloco",
           "chat_template", "cuda_runtime"}
ARCH_PATTERN = re.compile(r"sm_[0-9]+[a-z]?")


def _detect_cuda_archs():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return ("sm_86",)
    detected = []
    for line in output.splitlines():
        capability = line.strip().replace(".", "")
        candidate = f"sm_{capability}"
        if ARCH_PATTERN.fullmatch(candidate) and candidate not in detected:
            detected.append(candidate)
    return tuple(detected) if detected else ("sm_86",)


def parse_cuda_archs(raw):
    """Parse SWAGE_CUDA_ARCH into a validated tuple of nvcc SM architectures."""
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        return _detect_cuda_archs()
    archs = []
    for part in raw.split(","):
        arch = part.strip()
        if not ARCH_PATTERN.fullmatch(arch):
            raise ValueError(f"Invalid CUDA architecture '{arch}'. Expected values like sm_86 or sm_80,sm_89.")
        if arch not in archs:
            archs.append(arch)
    if not archs:
        raise ValueError("Set SWAGE_CUDA_ARCH to an nvcc architecture such as sm_86")
    return tuple(archs)


def nvcc_arch_flags(archs):
    """Build -gencode flags for one or more SM architectures."""
    flags = []
    for arch in archs:
        suffix = arch.removeprefix("sm_")
        flags.extend(["-gencode", f"arch=compute_{suffix},code={arch}"])
    return flags


def find_nvcc():
    """Locate nvcc on PATH, CUDA_HOME, CUDA_PATH, or /usr/local/cuda."""
    from_path = shutil.which("nvcc")
    if from_path:
        return Path(from_path).resolve()
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_name)
        if root:
            candidate = Path(root) / "bin" / "nvcc"
            if candidate.is_file():
                return candidate.resolve()
    fallback = Path("/usr/local/cuda/bin/nvcc")
    if fallback.is_file():
        return fallback.resolve()
    raise RuntimeError("Could not locate nvcc. Install the CUDA Toolkit or set CUDA_HOME.")


def linux_cuda_link_flags(nvcc_path):
    """Return -L and -rpath flags for the CUDA library directory on Linux."""
    cuda_root = Path(nvcc_path).parent.parent
    flags = []
    for relative in ("lib64", "lib/x86_64-linux-gnu"):
        library_dir = cuda_root / relative
        if library_dir.is_dir():
            flags.extend([f"-L{library_dir}", "-Xlinker", f"-rpath={library_dir}"])
    return flags


class RuntimeModules(build_py):
    def find_package_modules(self, package, package_dir):
        return [item for item in super().find_package_modules(package, package_dir) if item[1] in MODULES]


class CudaBuild(build_ext):
    def get_ext_filename(self, fullname):
        parts = fullname.split(".")
        name = "swage_native.dll" if sys.platform == "win32" else "libswage_native.so"
        return os.path.join(*parts[:-1], name)

    def build_extension(self, extension):
        archs = parse_cuda_archs(os.environ.get("SWAGE_CUDA_ARCH"))
        target = Path(self.get_ext_fullpath(extension.name)).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parent
        output = Path(self.build_temp).resolve()
        output.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            if len(archs) != 1:
                raise ValueError("Windows wheel builds accept a single SWAGE_CUDA_ARCH value.")
            command = ["pwsh", "-NoProfile", "-File", str(root / "build.ps1"), "-Arch", archs[0],
                       "-WheelOutput", str(output)]
        elif sys.platform == "linux":
            nvcc = find_nvcc()
            command = [
                str(nvcc), "-std=c++17", "-O3", *nvcc_arch_flags(archs),
                "-Xcompiler", "-fPIC", "--shared",
                str(root / "engine.cu"), str(root / "decoder.cu"),
                *linux_cuda_link_flags(nvcc),
                "-lcublas", "-lcublasLt", "-o", str(target),
            ]
        else:
            raise RuntimeError("Building swage-cuda requires Windows or Linux and the CUDA Toolkit")
        subprocess.run(command, check=True)
        if sys.platform == "win32":
            shutil.copyfile(output / target.name, target)
        if not target.is_file():
            raise RuntimeError(f"CUDA compiler did not produce {target.name}")


if __name__ == "__main__":
    setup(ext_modules=[Extension("swage_cuda._engine", sources=["engine.cu", "decoder.cu"])],
          cmdclass={"build_py": RuntimeModules, "build_ext": CudaBuild})
