#Requires -Version 5.1
<#
.SYNOPSIS
    Build the C++ core (ONNX Runtime + OpenCV) and the native C++ GUI on Windows.

.DESCRIPTION
    OpenCV is resolved in this order:
      1. -OpenCVDir <path> (folder containing OpenCVConfig.cmake)
      2. the OpenCV_DIR environment variable
      3. a prebuilt OpenCV pack in C:\opencv\build
      4. vcpkg, when VCPKG_ROOT or VCPKG_INSTALLATION_ROOT is set (vcpkg.json)
      5. an OpenCV installation already visible to CMake

    A pack carries one config per toolset family and its top-level config only
    accepts the families it knows about. When it does not know this compiler,
    the generated config under x64\vc<NN>\lib is used instead; that one has no
    toolset check.

    The generator is the newest Visual Studio CMake has a generator for. When
    CMake has none for the installed Visual Studio (a newer one, e.g. Visual
    Studio 18), Ninja is used inside the MSVC environment (vcvars64.bat).
    -Generator forces a specific generator.

    The ONNX Runtime SDK must be in third_party\onnxruntime (fetch_deps.ps1).
    -Version sets the string baked into the GUI's About dialog (CI passes the
    release version; the default keeps the development string).

.EXAMPLE
    .\scripts\build.ps1
    .\scripts\build.ps1 -CoreOnly
    .\scripts\build.ps1 -OpenCVDir C:\opencv\build
#>
[CmdletBinding()]
param(
    [switch]$CoreOnly,
    [switch]$GuiOnly,
    [string]$OpenCVDir = "",
    [string]$Generator = "",
    [string]$Version = "0.0.0-dev",
    [int]$Jobs = 0
)

$ErrorActionPreference = "Stop"

# Newest Visual Studio with the C++ tools, as vswhere reports it.
function Get-VisualStudio {
    $pf86 = ${env:ProgramFiles(x86)}
    if (-not $pf86) { return $null }
    $vswhere = Join-Path $pf86 "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return $null }
    $found = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json | ConvertFrom-Json
    if (-not $found) { return $null }
    return @{
        Path    = $found[0].installationPath
        Version = [version]$found[0].installationVersion
    }
}

# vcvars64.bat of the newest MSVC toolset on disk. Used when vswhere cannot see
# the installation, which is how the Ninja path finds its compiler.
function Find-VCVars {
    $found = @()
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if (-not $base) { continue }
        $found += Get-ChildItem "$base\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" `
            -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    }
    $best = $null
    $bestVersion = [version]"0.0"
    foreach ($bat in $found) {
        $vc = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $bat))
        $tools = Join-Path $vc "Tools\MSVC"
        $newest = Get-ChildItem $tools -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^\d+(\.\d+)+$' } |
            ForEach-Object { [version]$_.Name } |
            Sort-Object -Descending | Select-Object -First 1
        if ($newest -and $newest -gt $bestVersion) {
            $bestVersion = $newest
            $best = $bat
        }
    }
    return $best
}

# Load the MSVC environment (INCLUDE/LIB/PATH) into this process, so Ninja finds
# the compiler and the CRT without a Developer Command Prompt.
function Import-VCToolsEnvironment {
    param([string]$VCVars)
    # vcvars prints a banner on stdout; `set` after it dumps the environment.
    $lines = cmd.exe /c "call `"$VCVars`" >nul 2>&1 && set"
    foreach ($line in $lines) {
        $split = $line.IndexOf("=")
        if ($split -gt 0) {
            Set-Item -Path ("env:" + $line.Substring(0, $split)) -Value $line.Substring($split + 1)
        }
    }
}

# A prebuilt pack's top-level config rejects a toolset family it does not ship,
# so prefer the generated config under x64\vc<NN>\lib when there is one.
function Resolve-OpenCVDir {
    param([string]$Dir)
    if (-not (Test-Path (Join-Path $Dir "OpenCVConfig.cmake"))) { return $Dir }
    $x64 = Join-Path $Dir "x64"
    if (-not (Test-Path $x64)) { return $Dir }
    $vc = Get-ChildItem $x64 -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^vc\d+$' -and (Test-Path (Join-Path $_.FullName "lib\OpenCVConfig.cmake")) } |
        Sort-Object { [int]$_.Name.Substring(2) } -Descending |
        Select-Object -First 1
    if ($vc) { return (Join-Path $vc.FullName "lib") }
    return $Dir
}

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $ortHeader = Join-Path $root "third_party\onnxruntime\include\onnxruntime_cxx_api.h"
    if (-not (Test-Path $ortHeader)) {
        throw "ONNX Runtime is missing. Run .\scripts\fetch_deps.ps1 first."
    }
    if (-not (Test-Path (Join-Path $root "models\det_10g.onnx")) -or
        -not (Test-Path (Join-Path $root "models\inswapper_128.onnx"))) {
        Write-Warning "models are missing. Run .\scripts\fetch_models.ps1 first."
    }

    if ($Jobs -le 0) {
        $Jobs = if ($env:NUMBER_OF_PROCESSORS) { [int]$env:NUMBER_OF_PROCESSORS } else { 4 }
    }

    # Generators this CMake knows about, so a Visual Studio newer than its
    # generator list (18, for instance) falls through to Ninja.
    $vsGenerators = @{}
    foreach ($line in (& cmake --help)) {
        if ($line -match '(Visual Studio \d+ \d+)') { $vsGenerators[$Matches[1]] = $true }
    }

    if (-not $Generator) {
        $vs = Get-VisualStudio
        if ($vs) {
            $name = switch ([int]$vs.Version.Major) {
                16 { "Visual Studio 16 2019" }
                17 { "Visual Studio 17 2022" }
                default { "" }
            }
            if ($name -and $vsGenerators.ContainsKey($name)) { $Generator = $name }
        }
    }
    if (-not $Generator -and (Get-Command ninja -ErrorAction SilentlyContinue)) {
        $vcvars = Find-VCVars
        if ($vcvars) { $Generator = "Ninja" }
    }
    if ($Generator -eq "Ninja" -and -not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vcvars = Find-VCVars
        if (-not $vcvars) {
            throw "Ninja needs the MSVC environment; no vcvars64.bat was found."
        }
        Write-Host "==> MSVC environment: $vcvars"
        Import-VCToolsEnvironment -VCVars $vcvars
    }
    $singleConfig = $Generator -and $Generator -notlike "Visual Studio*"
    $shown = if ($Generator) { $Generator } else { "CMake default" }
    Write-Host "==> generator: $shown"

    $opencv = ""
    if ($OpenCVDir) {
        $opencv = $OpenCVDir
    } elseif ($env:OpenCV_DIR) {
        $opencv = $env:OpenCV_DIR
    } else {
        foreach ($guess in @("$env:SystemDrive\opencv\build", "$env:ProgramFiles\opencv\build")) {
            if (Test-Path (Join-Path $guess "OpenCVConfig.cmake")) { $opencv = $guess; break }
        }
    }

    if (-not $GuiOnly) {
        $configure = @(
            "-S", ".", "-B", "build",
            "-DCMAKE_BUILD_TYPE=Release"
        )
        if ($Generator) { $configure += @("-G", $Generator) }
        if ($opencv) {
            $resolved = (Resolve-OpenCVDir -Dir $opencv) -replace '\\', '/'
            Write-Host "==> OpenCV: $resolved"
            $configure += "-DOpenCV_DIR=$resolved"
        } elseif ($env:VCPKG_ROOT -or $env:VCPKG_INSTALLATION_ROOT) {
            $vcpkg = if ($env:VCPKG_ROOT) { $env:VCPKG_ROOT } else { $env:VCPKG_INSTALLATION_ROOT }
            $toolchain = Join-Path $vcpkg "scripts\buildsystems\vcpkg.cmake"
            if (Test-Path $toolchain) {
                if (-not (Test-Path (Join-Path $vcpkg "installed\x64-windows\include\opencv2"))) {
                    Write-Warning "vcpkg has no OpenCV installed; run 'vcpkg install opencv4:x64-windows' or pass -OpenCVDir."
                }
                $configure += "-DCMAKE_TOOLCHAIN_FILE=$toolchain"
            } else {
                Write-Warning "vcpkg found but $toolchain does not exist; relying on CMake's OpenCV lookup."
            }
        }

        Write-Host "==> configuring core (CMake)"
        & cmake @configure
        if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }

        Write-Host "==> building core + ffbench"
        & cmake --build build --config Release -j $Jobs
        if ($LASTEXITCODE -ne 0) { throw "cmake build failed" }
    }

    if (-not $CoreOnly) {
        if (-not $GuiOnly) {
            $coreLib = Join-Path $root "build\faceforge.lib"
            if (-not (Test-Path $coreLib)) {
                throw "The core is not built. Run .\scripts\build.ps1 -CoreOnly first."
            }
        }
        $guiConfigure = @("-S", "gui-native", "-B", "build-native", "-DFACEFORGE_VERSION=$Version")
        if ($Generator) { $guiConfigure += @("-G", $Generator) }
        if ($singleConfig) { $guiConfigure += "-DCMAKE_BUILD_TYPE=Release" }
        Write-Host "==> configuring GUI (native C++/AMUIE)"
        & cmake @guiConfigure
        if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }

        Write-Host "==> building GUI"
        & cmake --build build-native --config Release -j $Jobs
        if ($LASTEXITCODE -ne 0) { throw "GUI build failed" }
        Write-Host "==> binary: build-native\faceforge-gui.exe"
    }

    Write-Host "==> build complete"
} finally {
    Pop-Location
}
