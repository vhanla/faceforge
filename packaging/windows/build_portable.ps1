#Requires -Version 5.1
<#
.SYNOPSIS
    Build the portable Windows zip from an existing build-native directory.

.EXAMPLE
    .\packaging\windows\build_portable.ps1 -Version 0.2.0
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Version
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "packaging_common.ps1")

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dist = Join-Path $root "dist"
$pkg = "faceforge-$Version-windows-x64"
$stage = Join-Path $dist $pkg

New-AppStage -Root $root -Stage $stage

$zip = Join-Path $dist "$pkg.zip"
Compress-Archive -Path $stage -DestinationPath $zip -Force
Remove-Item -Recurse -Force $stage
Write-Host "==> $zip"
