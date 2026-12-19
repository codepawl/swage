param([ValidatePattern('^sm_[0-9]+[a-z]?$')][string]$Arch='sm_86', [switch]$BenchFlash)
$ErrorActionPreference='Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install the Visual Studio x64 C++ tools.' }
$root = Split-Path $PSScriptRoot
$out = New-Item -Force -ItemType Directory -Path (Join-Path $root 'build/native')
Push-Location $out.FullName
try {
    if ($BenchFlash) {
        & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 -arch=$Arch ..\..\native\bench_flash.cu -lcublas -o bench_flash.exe"
        if ($LASTEXITCODE) { throw 'Flash benchmark build failed.' }
        return
    }
    & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 -arch=$Arch --shared ..\..\native\engine.cu ..\..\native\decoder.cu -lcublas -lcublasLt -o swage_native.dll"
    if ($LASTEXITCODE) { throw 'CUDA build failed.' }
} finally { Pop-Location }
