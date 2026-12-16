# Requires MSBuild on PATH, Inno Setup 6 and the release Rust DLL.
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\..\.."
try {
    $version = (Get-Content Cargo.toml | Select-String '^version = "([^"]+)"').Matches[0].Groups[1].Value
    $dir = "$PWD\build\native-win"
    if (Test-Path $dir) { throw "Use a clean build/native-win directory to avoid shipping stale files." }
    msbuild apps/windows/AnomaSlice.WinUI/AnomaSlice.WinUI.csproj /restore /t:Build /p:SelfContained=true /p:Configuration=Release /p:Platform=x64 /p:RuntimeIdentifier=win-x64 /p:RuntimeIdentifiers=win-x64
    if ($LASTEXITCODE) { throw 'Build failed' }
    $out = 'apps/windows/AnomaSlice.WinUI/bin/x64/Release/net8.0-windows10.0.19041.0/win-x64'
    Copy-Item -LiteralPath $out -Destination $dir -Recurse

    function Set-ReleaseSignature([string]$File) {
        if (!$env:WINDOWS_SIGN_THUMBPRINT) { return }
        signtool sign /sha1 $env:WINDOWS_SIGN_THUMBPRINT /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $File
        if ($LASTEXITCODE) { throw "Signing failed for $File" }
        signtool verify /pa $File
        if ($LASTEXITCODE) { throw "Signature verification failed for $File" }
    }

    foreach ($name in 'AnomaSlice.exe', 'AnomaSlice.dll', 'AnomaSlice.Interop.dll', 'anomaslice_ffi.dll', 'coreclr.dll', 'AnomaSlice.pri') {
        if (!(Test-Path "$dir\$name")) { throw "Publish missing $name" }
        if ($name -ne 'coreclr.dll' -and $name -ne 'AnomaSlice.pri') { Set-ReleaseSignature "$dir\$name" }
    }
    $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (!(Test-Path $iscc)) { $iscc = (Get-Command iscc.exe).Source }
    & $iscc "/DAppVersion=$version" apps/windows/installer.iss
    if ($LASTEXITCODE) { throw 'Inno Setup failed' }
    $installer = "$PWD\dist\AnomaSlice-Windows-x64-Setup.exe"
    Set-ReleaseSignature $installer
    if (!$env:WINDOWS_SIGN_THUMBPRINT) { Write-Warning 'Unsigned Windows build' }
}
finally { Pop-Location }
