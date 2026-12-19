# SPDX-License-Identifier: MIT
# Pinned Windows x64 build inputs. No global SDK or Python install changes.
$ErrorActionPreference = 'Stop'
$vendor = New-Item -Force -ItemType Directory -Path (Join-Path (Split-Path $PSScriptRoot) 'build/vendor')

function Install-SwageHeaders([string]$Repo, [string]$Version, [string]$Hash) {
    $dir = Join-Path $vendor "$Repo-$Version"
    $archive = Join-Path $vendor "$Repo.tar.gz"
    if (!(Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $Hash) {
        curl.exe -fsSL --retry 3 "https://codeload.github.com/NVIDIA/$Repo/tar.gz/refs/tags/v$Version" -o $archive
        if ($LASTEXITCODE) { throw "Download failed for $Repo" }
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne $Hash) { throw "Invalid $Repo archive digest" }
    if (!(Test-Path -LiteralPath "$dir/.swage-installed")) {
        tar.exe -xzf $archive -C $vendor
        if ($LASTEXITCODE) { throw "Header extraction failed for $Repo" }
        Set-Content -LiteralPath "$dir/.swage-installed" -Value $Hash
    }
}

Install-SwageHeaders cudnn-frontend 1.35.1 786298536840F163AEE4EC1E76D3E9419B7862D4372E489D440CB01E33C25836
Install-SwageHeaders cutlass 4.9.0 9D64FE4F29D02B040EE43907B20710E2951C75A9E42C0353FFF3428D160ED3A5
$runtime = Join-Path $vendor 'cudnn'
if (!(Test-Path "$runtime/nvidia_cudnn_cu13-9.29.0.40.dist-info") -or
    !(Test-Path "$runtime/nvidia/cudnn/bin/cudnn64_9.dll")) {
    uv pip install --python 3.13 --no-deps --target $runtime --require-hashes -r "$PSScriptRoot/requirements-cudnn.txt"
    if ($LASTEXITCODE) { throw 'Install uv and Python 3.13 to fetch the cuDNN runtime.' }
}
