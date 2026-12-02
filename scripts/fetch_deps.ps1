#Requires -Version 5.1
<#
.SYNOPSIS
    Download the ONNX Runtime C/C++ SDK used by the native core.

.DESCRIPTION
    The default package is the CUDA 13 build (ORT 1.31.x). It is dynamically
    linked against the CUDA 13 runtime and cuDNN 9; those must be installed on
    the machine (or their DLLs on PATH) for the CUDA provider to load.

    For a CPU-only machine use -Flavor cpu (smaller download, no CUDA). For a
    machine with the CUDA 12 runtime use -Flavor gpu_cuda12 -Version 1.26.0;
    1.26 is the last release with a CUDA 12 GPU build.

    The SDK is taken from the GitHub release zip, which keeps a separate asset
    per CUDA flavor. When that download fails the script falls back to the
    NuGet packages, which carry the same layout (include\ and lib\). NuGet
    publishes one GPU build per version, so the fallback only serves the CUDA
    flavor of that version (CUDA 12 up to 1.26, CUDA 13 from 1.27 on).

.EXAMPLE
    .\scripts\fetch_deps.ps1
    .\scripts\fetch_deps.ps1 -Flavor cpu
    .\scripts\fetch_deps.ps1 -Flavor gpu_cuda12 -Version 1.26.0
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [ValidateSet("gpu_cuda13", "gpu_cuda12", "cpu")]
    [string]$Flavor = ""
)

$ErrorActionPreference = "Stop"

if (-not $Version) {
    $Version = if ($env:ORT_VERSION) { $env:ORT_VERSION } else { "1.31.1" }
}
if (-not $Flavor) {
    $Flavor = if ($env:ORT_FLAVOR) { $env:ORT_FLAVOR } else { "gpu_cuda13" }
}

# GitHub releases keep one asset per CUDA flavor; NuGet ships a single GPU
# build per version. Release 1.27 and later are CUDA 13, 1.26 and earlier are
# CUDA 12, so the NuGet fallback can only serve the matching flavor.
$Cuda13From = [version]"1.27.0"
$nugetFlavor = if ([version]$Version -ge $Cuda13From) { "gpu_cuda13" } else { "gpu_cuda12" }

$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "third_party\onnxruntime"
$stage = Join-Path $root "third_party"

# A usable Windows SDK has the headers and the import library; the SDK fetched
# by fetch_deps.sh is a Linux one and ships no .lib, so it does not count.
if ((Test-Path (Join-Path $dest "include\onnxruntime_cxx_api.h")) -and
    (Test-Path (Join-Path $dest "lib\onnxruntime.lib"))) {
    $dll = Join-Path $dest "lib\onnxruntime.dll"
    $found = if (Test-Path $dll) { (Get-Item $dll).VersionInfo.ProductVersion } else { "unknown" }
    Write-Host "ONNX Runtime already present in $dest (runtime $found)"
    Write-Host "     delete the folder to fetch another flavor or version"
    exit 0
}

# Extract the SDK out of a NuGet package into the layout the core expects:
# include/*.h plus lib/*.lib and lib/*.dll (next to onnxruntime.dll).
function Get-ORTFromNuGet {
    param(
        [string]$Version,
        [string]$Flavor,
        [string]$Dest
    )

    $id = if ($Flavor -eq "cpu") { "microsoft.ml.onnxruntime" }
          else { "microsoft.ml.onnxruntime.gpu.windows" }
    if ($Flavor -ne "cpu" -and $Flavor -ne $nugetFlavor) {
        throw "NuGet only publishes the $nugetFlavor build for $Version; " +
              "use -Flavor $nugetFlavor, or -Version 1.26.0 for a CUDA 12 build."
    }

    $url = "https://api.nuget.org/v3-flatcontainer/$id/$Version/$id.$Version.nupkg"
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) "$id.$Version.nupkg"
    $zip = Join-Path ([System.IO.Path]::GetTempPath()) "$id.$Version.zip"
    $unpack = Join-Path $stage "_ort-nuget"

    Write-Host "==> downloading ONNX Runtime $Version ($Flavor, NuGet)"
    Write-Host "    $url"
    # Progress rendering makes Invoke-WebRequest extremely slow for large files.
    $oldProgress = $ProgressPreference
    $ProgressPreference = "SilentlyContinue"
    try {
        Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
    } finally {
        $ProgressPreference = $oldProgress
    }

    Write-Host "==> extracting"
    Copy-Item $tmp $zip -Force # Expand-Archive only takes a .zip
    if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
    Expand-Archive -Path $zip -DestinationPath $unpack -Force

    $inc = Join-Path $unpack "buildTransitive\native\include"
    if (-not (Test-Path (Join-Path $inc "onnxruntime_cxx_api.h"))) {
        $inc = (Get-ChildItem $unpack -Recurse -Filter "onnxruntime_cxx_api.h" -File |
                Select-Object -First 1).DirectoryName
    }
    $lib = Join-Path $unpack "runtimes\win-x64\native"
    if (-not (Test-Path (Join-Path $lib "onnxruntime.lib"))) {
        $lib = (Get-ChildItem $unpack -Recurse -Filter "onnxruntime.lib" -File |
                Select-Object -First 1).DirectoryName
    }
    if (-not $inc -or -not $lib) {
        throw "$id $Version does not carry a Windows SDK (headers and onnxruntime.lib)"
    }

    if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
    New-Item -ItemType Directory -Force -Path (Join-Path $Dest "include") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $Dest "lib") | Out-Null
    Copy-Item (Join-Path $inc "*.h") (Join-Path $Dest "include") -Force
    Copy-Item (Join-Path $lib "*.lib") (Join-Path $Dest "lib") -Force
    Copy-Item (Join-Path $lib "*.dll") (Join-Path $Dest "lib") -Force

    Remove-Item -Recurse -Force $unpack -ErrorAction SilentlyContinue
    Remove-Item -Force $tmp, $zip -ErrorAction SilentlyContinue
}

if ($Flavor -eq "cpu") {
    $pkg = "onnxruntime-win-x64-$Version"
} else {
    $pkg = "onnxruntime-win-x64-$Flavor-$Version"
}

$url = "https://github.com/microsoft/onnxruntime/releases/download/v$Version/$pkg.zip"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "$pkg.zip"

Write-Host "==> downloading ONNX Runtime $Version ($Flavor)"
Write-Host "    $url"
# Progress rendering makes Invoke-WebRequest extremely slow for large files.
$oldProgress = $ProgressPreference
$ProgressPreference = "SilentlyContinue"
$release = $true
try {
    Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
} catch {
    $release = $false
    Write-Warning "release download failed: $($_.Exception.Message)"
} finally {
    $ProgressPreference = $oldProgress
}

if ($release) {
    Write-Host "==> extracting"
    Expand-Archive -Path $tmp -DestinationPath $stage -Force
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    Move-Item -Path (Join-Path $stage $pkg) -Destination $dest
    Remove-Item -Path $tmp -Force
} else {
    Get-ORTFromNuGet -Version $Version -Flavor $Flavor -Dest $dest
}

if (-not (Test-Path (Join-Path $dest "include\onnxruntime_cxx_api.h"))) {
    throw "extraction did not produce the expected include/ directory"
}
if (-not (Test-Path (Join-Path $dest "lib\onnxruntime.lib"))) {
    throw "extraction did not produce lib\onnxruntime.lib"
}

if ($Flavor -eq "cpu") {
    Write-Host "==> CPU build: no CUDA runtime needed"
} else {
    $cuda = if ($Flavor -eq "gpu_cuda12") { "12" } else { "13" }
    Write-Host "==> this build loads the CUDA $cuda runtime and cuDNN 9; both must be on PATH"
}
Write-Host "==> ONNX Runtime ready at $dest"
