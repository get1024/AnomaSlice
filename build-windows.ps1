# Run in a Visual Studio Developer PowerShell with Inno Setup 6 installed.
$ErrorActionPreference = "Stop"
& "$PSScriptRoot/apps/windows/build-windows-native.ps1" -SkipWinUI
& "$PSScriptRoot/apps/windows/package.ps1"
