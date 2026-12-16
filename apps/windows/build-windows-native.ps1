[CmdletBinding()]
param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [switch]$SkipWinUI
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

Push-Location $repoRoot
try {
    Write-Host "1/3 Building Rust shared engine & FFI DLL ($Configuration)..."
    $hasMsvcLink = $null -ne (Get-Command link.exe -ErrorAction SilentlyContinue)
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $msbuildPath = $null
    if (Test-Path $vswhere) {
        $msbuildPath = & $vswhere -latest -prerelease -products * -requires Microsoft.Component.MSBuild -find "MSBuild\**\Bin\MSBuild.exe" | Select-Object -First 1
    }

    if ($hasMsvcLink -or (Test-Path "${env:ProgramFiles}\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\link.exe")) {
        cargo build -p anomaslice-ffi --release
    } else {
        Write-Host "MSVC link.exe not found; compiling Rust FFI via stable-x86_64-pc-windows-gnu..."
        cargo +stable-x86_64-pc-windows-gnu build -p anomaslice-ffi --release
    }

    if ($LASTEXITCODE -ne 0) { throw "Rust build failed." }

    Write-Host "2/3 Running .NET Interop & ViewModel tests against anomaslice_ffi.dll..."
    dotnet test apps\windows\AnomaSlice.Interop.Tests\AnomaSlice.Interop.Tests.csproj -c $Configuration --logger "console;verbosity=normal"
    if ($LASTEXITCODE -ne 0) { throw ".NET Interop test suite failed." }

    if (-not $SkipWinUI) {
        if (-not $msbuildPath) {
            Write-Warning "Visual Studio MSBuild (Windows App SDK PRI/XAML compiler) is not installed on this machine."
            Write-Warning "Install Visual Studio 2022 Build Tools with Windows App SDK / WinUI workload to compile AnomaSlice.WinUI locally, or use GitHub Actions (.github/workflows/release.yml)."
            return
        }
        Write-Host "3/3 Building Windows 11 WinUI 3 + Win2D application via MSBuild..."
        & $msbuildPath apps\windows\AnomaSlice.WinUI\AnomaSlice.WinUI.csproj /restore /p:Configuration=$Configuration /p:Platform=x64 /p:RuntimeIdentifier=win-x64
        if ($LASTEXITCODE -ne 0) { throw "WinUI 3 build failed." }
    }
}
finally {
    Pop-Location
}
