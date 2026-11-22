#Requires -Version 5.1
<#
.SYNOPSIS
    Build the Windows Inno Setup installer from an existing build-native directory.

.DESCRIPTION
    Runs iscc with the version, source and output paths. This is the same
    script the release workflow uses, so it can be reproduced locally.

.EXAMPLE
    .\packaging\windows\build_installer.ps1 -Version 0.2.0
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$Iscc = "iscc"
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "packaging_common.ps1")

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dist = Join-Path $root "dist"
$iss = Join-Path $PSScriptRoot "faceforge.iss"
$stage = Join-Path $dist "installer-stage"

# Stage only the binaries (plus the MSVC runtime) so the installer does not
# embed the CMake/VS build tree.
New-AppStage -Root $root -Stage $stage -BinariesOnly
try {
    & $Iscc `
        "/DVersion=$Version" `
        "/DSourceDir=$stage" `
        "/DOutputDir=$dist" `
        "/DRepoRoot=$root" `
        $iss
    if ($LASTEXITCODE -ne 0) { throw "iscc failed with exit code $LASTEXITCODE" }
} finally {
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
}

Get-ChildItem (Join-Path $dist "*.exe") | ForEach-Object { Write-Host "==> $($_.FullName)" }
