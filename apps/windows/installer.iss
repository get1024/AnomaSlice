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
Filename: "{app}\AnomaSlice.exe"; Parameters: "--update-cache {param:ANOMACACHE|none}"; Flags: nowait skipifnotsilent; Check: IsAppUpdate

[Code]
function OpenProcess(Access: LongWord; InheritHandle: Boolean; ProcessID: LongWord): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Milliseconds: LongWord): LongWord;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function IsAppUpdate: Boolean;
begin
  Result := StrToIntDef(ExpandConstant('{param:ANOMAUPDATE|0}'), 0) > 0;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  AppHandle: THandle;
begin
  Result := '';
  if not IsAppUpdate then Exit;
  AppHandle := OpenProcess($00100000, False, StrToInt(ExpandConstant('{param:ANOMAUPDATE}')));
  if AppHandle <> 0 then
  begin
    if WaitForSingleObject(AppHandle, 30000) <> 0 then
      Result := 'Please close AnomaSlice before continuing the update.';
    CloseHandle(AppHandle);
  end;
end;
