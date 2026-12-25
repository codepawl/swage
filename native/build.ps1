param([ValidatePattern('^((sm|compute)_[0-9]+[a-z]?(,\s*(sm|compute)_[0-9]+[a-z]?)*)?$')][string]$Arch='', [switch]$BenchFlash, [switch]$Vendor, [switch]$ExperimentalNF4, [string]$WheelOutput)
$ErrorActionPreference='Stop'
if ([string]::IsNullOrWhiteSpace($Arch)) {
    try {
        $detected = (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1).Trim()
        if ($detected -match '^([0-9]+)\.([0-9]+)$') {
            $Arch = "sm_$($Matches[1])$($Matches[2])"
        } else {
            $Arch = 'sm_86'
        }
    } catch {
        $Arch = 'sm_86'
    }
    Write-Host "Auto-detected CUDA arch: $Arch"
}
$gencodeFlags = @()
foreach ($rawArch in ($Arch -split ',')) {
    $entry = $rawArch.Trim()
    if ($entry -match '^sm_([0-9]+[a-z]?)$') {
        $suffix = $Matches[1]
        $gencodeFlags += "-gencode=arch=compute_$suffix,code=sm_$suffix"
    } elseif ($entry -match '^compute_([0-9]+[a-z]?)$') {
        $suffix = $Matches[1]
        $gencodeFlags += "-gencode=arch=compute_$suffix,code=compute_$suffix"
    } else {
        throw "Invalid CUDA architecture '$entry'. Expected sm_XX or compute_XX."
    }
}
$gencodeArg = $gencodeFlags -join ' '
$gateFlag = if ($ExperimentalNF4) { '-DSWAGE_EXPERIMENTAL_NF4' } else { '' }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Install the Visual Studio x64 C++ tools.' }
$root = Split-Path $PSScriptRoot
if ($WheelOutput -and ($BenchFlash -or $Vendor -or $ExperimentalNF4)) {
    throw 'Use the standard CUDA build for wheels.'
}
$destination = if ($WheelOutput) { $WheelOutput } else { Join-Path $root 'build/native' }
$out = New-Item -Force -ItemType Directory -Path $destination
Push-Location $out.FullName
try {
    if ($BenchFlash) {
        & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 $gencodeArg ..\..\native\bench_flash.cu -lcublas -o bench_flash.exe"
        if ($LASTEXITCODE) { throw 'Flash benchmark build failed.' }
        return
    }
    if ($Vendor) {
        & "$PSScriptRoot/vendor.ps1"
        & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && cl /nologo /c /bigobj /O2 /MD /EHsc /std:c++17 /Zc:__cplusplus /I`"%CUDA_PATH%\include`" /I`"%CUDA_PATH%\include\cccl`" /I..\vendor\cudnn-frontend-1.35.1\include /I..\vendor\cudnn\nvidia\cudnn\include ..\..\native\sdpa_cudnn.cpp"
        if ($LASTEXITCODE) { throw 'cuDNN frontend build failed.' }
        & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 $gencodeArg --expt-relaxed-constexpr -Xcompiler `"/MD /bigobj /Zc:preprocessor`" -I../vendor/cutlass-4.9.0/include -I../vendor/cutlass-4.9.0/tools/util/include -I../vendor/cutlass-4.9.0/examples/41_fused_multi_head_attention -c ../../native/sdpa_cutlass.cu"
        if ($LASTEXITCODE) { throw 'CUTLASS build failed.' }
        & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 $gencodeArg -Xcompiler `"/MD`" -DSWAGE_VENDOR $gateFlag --shared ../../native/engine.cu ../../native/decoder.cu sdpa_cudnn.obj sdpa_cutlass.obj -lcublas -lcublasLt -o swage_native.dll"
        if ($LASTEXITCODE) { throw 'Vendor build failed.' }
        return
    }
    & cmd.exe /d /c "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && nvcc -std=c++17 -O3 $gencodeArg $gateFlag --shared `"$PSScriptRoot\engine.cu`" `"$PSScriptRoot\decoder.cu`" -lcublas -lcublasLt -o swage_native.dll"
    if ($LASTEXITCODE) { throw 'CUDA build failed.' }
} finally { Pop-Location }
