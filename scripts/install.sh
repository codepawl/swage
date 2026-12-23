#!/bin/sh
set -eu

SWAGE_VERSION="${SWAGE_VERSION:-latest}"
SWAGE_RELEASE_BASE="${SWAGE_RELEASE_BASE:-}"
SWAGE_INSTALL_DIR="${SWAGE_INSTALL_DIR:-}"
SWAGE_SKIP_ARCH_CHECK="${SWAGE_SKIP_ARCH_CHECK:-0}"

if [ "$SWAGE_SKIP_ARCH_CHECK" != "1" ]; then
    os_name="$(uname -s)"
    arch_name="$(uname -m)"
    if [ "$os_name" != "Linux" ] || [ "$arch_name" != "x86_64" ]; then
        echo "[swage] Unsupported platform: ${os_name} ${arch_name}. Prebuilt Linux binaries target Linux x86_64." >&2
        exit 1
    fi
fi

if [ -n "$SWAGE_RELEASE_BASE" ]; then
    base_url="${SWAGE_RELEASE_BASE%/}"
elif [ "$SWAGE_VERSION" = "latest" ]; then
    base_url="https://github.com/codepawl/swage/releases/latest/download"
else
    case "$SWAGE_VERSION" in
        v*) tag="$SWAGE_VERSION" ;;
        *) tag="v$SWAGE_VERSION" ;;
    esac
    base_url="https://github.com/codepawl/swage/releases/download/${tag}"
fi

osc_progress() {
    if [ -t 2 ] && [ "${SWAGE_NO_UI:-0}" != "1" ]; then
        printf '\033]9;4;%s;%s\033\\' "$1" "$2" >&2
    fi
}

download_file() {
    url="$1"
    dest="$2"
    show_progress="${3:-0}"
    if command -v curl >/dev/null 2>&1; then
        if [ "$show_progress" = "1" ] && [ -t 2 ] && [ "${SWAGE_NO_UI:-0}" != "1" ]; then
            curl -fL --progress-bar --retry 3 -o "$dest" "$url"
        else
            curl -fsSL --retry 3 -o "$dest" "$url"
        fi
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dest" "$url"
    else
        echo "[swage] Error: curl or wget is required." >&2
        exit 1
    fi
}

compute_sha256() {
    file_path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file_path" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file_path" | awk '{print tolower($1)}'
    else
        echo "[swage] Error: sha256sum or shasum is required." >&2
        exit 1
    fi
}

asset_name="swage-linux-x64.tar.gz"
temp_dir="$(mktemp -d "${TMPDIR:-/tmp}/swage-install.XXXXXX")"
cleanup() {
    osc_progress 0 0
    rm -rf "$temp_dir"
}
trap cleanup EXIT INT TERM

echo "[swage] Downloading ${asset_name} from ${base_url}..."
osc_progress 3 0
download_file "${base_url}/${asset_name}" "${temp_dir}/${asset_name}" 1
download_file "${base_url}/SHA256SUMS.txt" "${temp_dir}/SHA256SUMS.txt" 0

echo "[swage] Verifying SHA-256 and extracting..."

expected_hash="$(awk -v target="$asset_name" '{
    name = $NF;
    sub(/^\*/, "", name);
    if (name == target) {
        print tolower($1);
        exit;
    }
}' "${temp_dir}/SHA256SUMS.txt")"

if [ -z "$expected_hash" ]; then
    echo "[swage] Error: checksum entry for ${asset_name} not found in SHA256SUMS.txt" >&2
    exit 1
fi

actual_hash="$(compute_sha256 "${temp_dir}/${asset_name}")"
if [ "$actual_hash" != "$expected_hash" ]; then
    echo "[swage] Error: SHA-256 mismatch for ${asset_name}: expected ${expected_hash}, got ${actual_hash}" >&2
    exit 1
fi

mkdir -p "${temp_dir}/extracted"
tar -xzf "${temp_dir}/${asset_name}" -C "${temp_dir}/extracted"

bundle_dir="${temp_dir}/extracted/swage-linux-x64"
if [ ! -f "${bundle_dir}/swage" ]; then
    bundle_dir="${temp_dir}/extracted"
fi
if [ ! -f "${bundle_dir}/swage" ] || [ ! -f "${bundle_dir}/libswage_native.so" ]; then
    echo "[swage] Error: archive ${asset_name} is missing swage or libswage_native.so" >&2
    exit 1
fi

if [ -n "$SWAGE_INSTALL_DIR" ]; then
    data_dir="$SWAGE_INSTALL_DIR"
    bin_dir="$SWAGE_INSTALL_DIR"
    use_symlink=0
else
    data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
    data_dir="${data_home}/swage"
    bin_dir="${HOME}/.local/bin"
    use_symlink=1
fi

mkdir -p "$data_dir"
for file_name in swage libswage_native.so README.md README.vi.md LICENSE; do
    if [ -f "${bundle_dir}/${file_name}" ]; then
        cp "${bundle_dir}/${file_name}" "${data_dir}/${file_name}"
    fi
done
chmod 755 "${data_dir}/swage"

if [ "$use_symlink" = "1" ]; then
    mkdir -p "$bin_dir"
    ln -sf "${data_dir}/swage" "${bin_dir}/swage"
fi

if [ "$SWAGE_SKIP_ARCH_CHECK" != "1" ]; then
    version_output="$("${bin_dir}/swage" --version 2>/dev/null || echo "swage")"
    echo "[swage] Installed ${version_output} (bundle in ${data_dir})"
    case ":${PATH}:" in
        *":${bin_dir}:"*) ;;
        *) echo "[swage] Add ${bin_dir} to your PATH: export PATH=\"${bin_dir}:\$PATH\"" ;;
    esac
    echo "[swage] Run 'swage doctor' to verify CUDA."
else
    echo "[swage] Extracted swage bundle into ${data_dir}"
fi
