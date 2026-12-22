; The Auto Studio installer (Inno Setup). Built by packaging/build_installer.py, which passes
; Version, Payload (folder with app, python, the window and Microsoft's installers) and PyDll.
#define Name "Auto Studio"

[Setup]
AppId={{6B0E3C52-6E0B-4B7E-9D7A-2F5C1A7E4D11}
AppName={#Name}
AppVersion={#Version}
AppVerName={#Name} {#Version}
AppPublisher=zahiddiff
AppPublisherURL=https://github.com/zahiddiff
DefaultDirName={localappdata}\Programs\AutoStudio
DisableProgramGroupPage=yes
DisableDirPage=no
PrivilegesRequired=lowest
; 64-bit, or it cannot see (and close) the running app
SetupArchitecture=x64
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
WizardStyle=modern dynamic
SetupIconFile={#Payload}\autostudio.ico
UninstallDisplayIcon={app}\AutoStudio.exe
UninstallDisplayName={#Name}
OutputBaseFilename=AutoStudio-Setup
Compression=lzma2
SolidCompression=yes
CloseApplications=no

[Messages]
SelectDirLabel3=Setup will install [name] into the following folder. The AI models are downloaded into it later: choose a drive with about 20 GB free.

[Tasks]
Name: desktopicon; Description: "Put a shortcut on the desktop"

[InstallDelete]
Type: filesandordirs; Name: "{app}\app"
Type: files; Name: "{app}\version.txt"

[Files]
Source: "{#Payload}\python\*"; DestDir: "{app}\python"; Flags: recursesubdirs ignoreversion; Check: NeedPython
Source: "{#Payload}\app\*"; DestDir: "{app}\app"; Flags: recursesubdirs ignoreversion
Source: "{#Payload}\window\*"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Payload}\redist\vc_redist.x64.exe"; Flags: dontcopy noencryption
Source: "{#Payload}\redist\MicrosoftEdgeWebview2Setup.exe"; Flags: dontcopy noencryption

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\AutoStudio.exe"; AppUserModelID: "zahiddiff.AutoStudio"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\AutoStudio.exe"; AppUserModelID: "zahiddiff.AutoStudio"; Tasks: desktopicon

[Run]
Filename: "{app}\AutoStudio.exe"; Description: "Open {#Name}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\webview"
Type: files; Name: "{app}\version.txt"

[Code]
var
  PythonNeeded, DeleteData: Boolean;

function NeedPython: Boolean;
begin
  Result := PythonNeeded;
end;

{ Setup replaces the folders "app" and "python", so it must not land in a folder with other files. }
function NextButtonClick(CurPageID: Integer): Boolean;
var
  F: TFindRec;
  Dir: String;
  Other: Boolean;
begin
  Result := True;
  if CurPageID <> wpSelectDir then exit;
  Dir := WizardDirValue;
  Other := False;
  if not DirExists(Dir + '\app\autostudio') and not DirExists(Dir + '\data\workspace') and FindFirst(Dir + '\*', F) then
  try
    repeat
      if (F.Name <> '.') and (F.Name <> '..') then Other := True;
    until Other or not FindNext(F);
  finally
    FindClose(F);
  end;
  if Other then
  begin
    SuppressibleMsgBox('This folder already has other files in it. Choose an empty or new folder.', mbError, MB_OK, IDOK);
    Result := False;
  end;
end;

{ Runs a small PowerShell line on the Auto Studio programs of this folder; returns its exit code. }
function OnRunning(Action: String): Integer;
var
  Dir: String;
begin
  Dir := ExpandConstant('{app}');
  StringChangeEx(Dir, '''', '''''', True);
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      '-NoProfile -NonInteractive -Command "$p = @(Get-Process python, AutoStudio -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith(''' +
      Dir + '\'', ''OrdinalIgnoreCase'') }); ' + Action + '"', '', SW_HIDE, ewWaitUntilTerminated, Result) then
    Result := 0;
end;

function CloseRunning: Boolean;
begin
  Result := True;
  if OnRunning('exit $p.Count') = 0 then exit;
  Result := SuppressibleMsgBox('Auto Studio is open and will be closed. Pictures it is still making continue the next time you open it.',
    mbInformation, MB_OKCANCEL, IDOK) = IDOK;
  if Result then
    OnRunning('$p | Stop-Process -Force; $p | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue; exit 0');
end;

function PythonRuns(Imports: String): Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{app}\python\python.exe'), '-c "import ' + Imports + '"', ExpandConstant('{app}'),
    SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

{ An update keeps the Python folder when it fits: it also holds the AI libraries (about 5 GB) that the
  app downloaded, and copying the basic libraries over them would mix two builds of onnxruntime. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not CloseRunning then
  begin
    Result := 'Close Auto Studio, then run Setup again.';
    exit;
  end;
  PythonNeeded := not (FileExists(ExpandConstant('{app}\python\{#PyDll}')) and
    PythonRuns('fastapi, uvicorn, multipart, PIL.Image, numpy, regex'));
  if PythonNeeded then
    DelTree(ExpandConstant('{app}\python'), True, True, True);
end;

function HasWebView2: Boolean;
var
  V: String;
begin
  Result := (RegQueryStringValue(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', V)
    or RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', V))
    and (V <> '') and (V <> '0.0.0.0');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if CurStep <> ssPostInstall then exit;
  if not HasWebView2 then
  begin
    WizardForm.StatusLabel.Caption := 'Installing the Microsoft WebView2 window...';
    ExtractTemporaryFile('MicrosoftEdgeWebview2Setup.exe');
    Exec(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', '', SW_SHOW, ewWaitUntilTerminated, Code);
    if not HasWebView2 then
      SuppressibleMsgBox('The Microsoft WebView2 window could not be installed. Check the internet connection, then run Setup again.', mbError, MB_OK, IDOK);
  end;
  { The cut-out library crashes with old Microsoft Visual C++ files, so it is loaded once here. }
  if not PythonRuns('onnxruntime') then
  begin
    WizardForm.StatusLabel.Caption := 'Installing the Microsoft Visual C++ files. Click Yes if Windows asks...';
    ExtractTemporaryFile('vc_redist.x64.exe');
    ShellExec('', ExpandConstant('{tmp}\vc_redist.x64.exe'), '/install /passive /norestart', '', SW_SHOW, ewWaitUntilTerminated, Code);
    if not PythonRuns('onnxruntime') then
      SuppressibleMsgBox('Restart the PC before you open Auto Studio, so the Microsoft Visual C++ files can finish installing.', mbInformation, MB_OK, IDOK);
  end;
end;

function InitializeUninstall: Boolean;
begin
  Result := CloseRunning;
  if Result and DirExists(ExpandConstant('{app}\data')) then
    DeleteData := SuppressibleMsgBox('Also delete your photos, finished pictures, settings and the downloaded AI models?' + #13#10#13#10 +
      'Yes: delete everything. This cannot be undone.' + #13#10 + 'No: keep them for when you install Auto Studio again.',
      mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if (CurUninstallStep = usPostUninstall) and DeleteData then
  begin
    Data := ExpandConstant('{app}\data');
    DelTree(Data + '\models', True, True, True);
    DelTree(Data + '\workspace', True, True, True);
    DelTree(Data + '\brand', True, True, True);
    DelTree(Data + '\exports', True, True, True);
    DelTree(Data + '\cache', True, True, True);
    DelTree(Data + '\car_memory', True, True, True);
    DeleteFile(Data + '\settings.json');
    DeleteFile(Data + '\car_labels.txt');
    DeleteFile(Data + '\log.txt');
    DeleteFile(Data + '\log-previous.txt');
    RemoveDir(Data);
    RemoveDir(ExpandConstant('{app}'));
  end;
end;
