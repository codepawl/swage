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
           "weight_source", "packed_cache", "memory_plan"}


class RuntimeModules(build_py):
    def find_package_modules(self, package, package_dir):
        return [item for item in super().find_package_modules(package, package_dir) if item[1] in MODULES]


class CudaBuild(build_ext):
    def get_ext_filename(self, fullname):
        parts = fullname.split(".")
        name = "swage_native.dll" if sys.platform == "win32" else "libswage_native.so"
        return os.path.join(*parts[:-1], name)

    def build_extension(self, extension):
        arch = os.environ.get("SWAGE_CUDA_ARCH", "sm_86")
        if not re.fullmatch(r"sm_[0-9]+[a-z]?", arch):
            raise ValueError("Set SWAGE_CUDA_ARCH to an nvcc architecture such as sm_86")
        target = Path(self.get_ext_fullpath(extension.name)).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).resolve().parent
        output = Path(self.build_temp).resolve()
        output.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            command = ["pwsh", "-NoProfile", "-File", str(root/"build.ps1"), "-Arch", arch,
                       "-WheelOutput", str(output)]
        elif sys.platform == "linux":
            command = ["nvcc", "-std=c++17", "-O3", "-arch="+arch, "-Xcompiler", "-fPIC",
                       "--shared", str(root/"engine.cu"), str(root/"decoder.cu"),
                       "-lcublas", "-lcublasLt", "-o", str(target)]
        else:
            raise RuntimeError("Building swage-cuda requires Windows or Linux and the CUDA Toolkit")
        subprocess.run(command, check=True)
        if sys.platform == "win32":
            shutil.copyfile(output/target.name, target)
        if not target.is_file():
            raise RuntimeError(f"CUDA compiler did not produce {target.name}")


setup(ext_modules=[Extension("swage_cuda._engine", sources=["engine.cu", "decoder.cu"])],
      cmdclass={"build_py": RuntimeModules, "build_ext": CudaBuild})
