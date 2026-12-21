#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
arch_list="${SWAGE_CUDA_ARCH:-auto}"
output_dir="${repo_root}/build/native"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      arch_list="${2:-}"
      shift 2
      ;;
    --wheel-output)
      output_dir="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

nvcc_bin=""
if command -v nvcc >/dev/null 2>&1; then
  nvcc_bin="$(command -v nvcc)"
elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  nvcc_bin="${CUDA_HOME}/bin/nvcc"
elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
  nvcc_bin="${CUDA_PATH}/bin/nvcc"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
  nvcc_bin="/usr/local/cuda/bin/nvcc"
else
  echo "Could not locate nvcc. Install the CUDA Toolkit or set CUDA_HOME." >&2
  exit 1
fi

if [[ -z "${arch_list}" || "${arch_list}" == "auto" ]]; then
  detected=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    detected="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u | sed 's/^/sm_/' | paste -sd, - || true)"
  fi
  arch_list="${detected:-sm_86}"
fi

gencode_flags=()
IFS=',' read -ra arch_items <<< "${arch_list}"
for raw_arch in "${arch_items[@]}"; do
  arch="${raw_arch// /}"
  if [[ "${arch}" =~ ^sm_([0-9]+[a-z]?)$ ]]; then
    suffix="${BASH_REMATCH[1]}"
    gencode_flags+=(-gencode "arch=compute_${suffix},code=sm_${suffix}")
  elif [[ "${arch}" =~ ^compute_([0-9]+[a-z]?)$ ]]; then
    suffix="${BASH_REMATCH[1]}"
    gencode_flags+=(-gencode "arch=compute_${suffix},code=compute_${suffix}")
  else
    echo "Invalid CUDA architecture '${arch}'. Expected values like sm_86 or compute_89." >&2
    exit 2
  fi
done

cuda_root="$(cd "$(dirname "${nvcc_bin}")/.." && pwd)"
link_flags=("-Xlinker" "-rpath=\$ORIGIN")
for relative_lib in "lib64" "lib/x86_64-linux-gnu"; do
  if [[ -d "${cuda_root}/${relative_lib}" ]]; then
    link_flags+=("-L${cuda_root}/${relative_lib}" "-Xlinker" "-rpath=${cuda_root}/${relative_lib}")
  fi
done

mkdir -p "${output_dir}"
target="${output_dir}/libswage_native.so"
"${nvcc_bin}" -std=c++17 -O3 "${gencode_flags[@]}" -Xcompiler -fPIC --shared \
  "${script_dir}/engine.cu" "${script_dir}/decoder.cu" \
  "${link_flags[@]}" -lcublas -lcublasLt -o "${target}"
echo "Built ${target}"
