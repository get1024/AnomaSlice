[Setup]
AppId=io.github.get1024.anomaslice.native
AppName=AnomaSlice
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
DefaultDirName={localappdata}\Programs\AnomaSlice
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\AnomaSlice.exe
OutputDir=..\..\dist
OutputBaseFilename=AnomaSlice-Windows-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
MinVersion=10.0.19041

[Files]
Source: "..\..\build\native-win\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs; Excludes: "*.pdb"

[Icons]
Name: "{userprograms}\AnomaSlice"; Filename: "{app}\AnomaSlice.exe"

[Run]
Filename: "{app}\AnomaSlice.exe"; Description: "Launch AnomaSlice"; Flags: nowait postinstall skipifsilent
