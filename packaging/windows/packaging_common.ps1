# Shared helpers for the Windows packaging scripts. Dot-source from a script in
# this directory:  . (Join-Path $PSScriptRoot "packaging_common.ps1")
#Requires -Version 5.1

# Locate the MSVC x64 C runtime redistributable directory (Microsoft.VC*.CRT).
# Returns $null when no Visual Studio / Build Tools redist is found.
function Get-VCRuntimeDir {
    $roots = @()
    if ($env:VCToolsRedistDir) {
        $roots += (Join-Path $env:VCToolsRedistDir "x64")
    }
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)})) {
        if (-not $base) { continue }
        $roots += (Get-ChildItem "$base\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64" `
                -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    }
    foreach ($dir in $roots) {
        if (-not (Test-Path $dir)) { continue }
        $crt = Get-ChildItem $dir -Directory -Filter "Microsoft.VC*.CRT" `
            -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($crt) { return $crt.FullName }
    }
    return $null
}

# Copy the MSVC runtime DLLs (msvcp140, vcruntime140, concrt140, ...) into
# $Destination so the app runs on machines without the VC++ redistributable.
# Returns $true when the DLLs were copied.
function Copy-VCRuntime {
    param([Parameter(Mandatory = $true)][string]$Destination)
    $crt = Get-VCRuntimeDir
    if (-not $crt) { return $false }
    Copy-Item (Join-Path $crt "*.dll") $Destination -Force
    return $true
}

# Stage a clean, distributable set of files under $Stage. Copies only the exe
# and the runtime DLLs next to it (plus, unless -BinariesOnly, the launcher,
# README and model-fetch scripts), never the CMake/VS build tree.
function New-AppStage {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Stage,
        [switch]$BinariesOnly
    )
    $bin = Join-Path $Root "build-native"
    if (-not (Test-Path (Join-Path $bin "faceforge-gui.exe"))) {
        throw "build-native\faceforge-gui.exe is missing; build the GUI first."
    }

    if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
    New-Item -ItemType Directory -Force -Path $Stage | Out-Null

    Copy-Item (Join-Path $bin "faceforge-gui.exe") $Stage -Force
    # core/onnxruntime/opencv DLLs live beside the exe (pinned output dir).
    Copy-Item (Join-Path $bin "*.dll") $Stage -Force
    if (-not (Copy-VCRuntime -Destination $Stage)) {
        Write-Warning "MSVC runtime DLLs not found; target machines need the VC++ redistributable."
    }

    if (-not $BinariesOnly) {
        Copy-Item (Join-Path $Root "packaging\windows\faceforge.cmd") $Stage -Force
        Copy-Item (Join-Path $Root "README.md") $Stage -Force
        New-Item -ItemType Directory -Force -Path (Join-Path $Stage "scripts") | Out-Null
        Copy-Item (Join-Path $Root "scripts\fetch_models.ps1") (Join-Path $Stage "scripts") -Force
        Copy-Item (Join-Path $Root "scripts\extract_emap.py") (Join-Path $Stage "scripts") -Force
    }
}
