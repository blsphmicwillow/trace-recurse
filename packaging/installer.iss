; Inno Setup script. Per-user install (no admin); silent mode is used by the auto-updater.
#define AppVersion GetEnv("APP_VERSION")
[Setup]
AppId={{6B2F3C1E-5A7D-4E8B-9C0F-7A1D2E3B4C5D}
AppName=TRACE RECURSE
AppVersion={#AppVersion}
AppPublisher=blsphmicwillow
DefaultDirName={localappdata}\Programs\TRACE RECURSE
DefaultGroupName=TRACE RECURSE
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=TraceRecurse-setup
SetupIconFile=..\assets\icon\trace-recurse.ico
UninstallDisplayIcon={app}\trace-recurse.exe
Compression=lzma2
SolidCompression=yes
CloseApplications=force
[Files]
Source: "..\target\release\app.exe"; DestDir: "{app}"; DestName: "trace-recurse.exe"; Flags: ignoreversion
[Icons]
Name: "{group}\TRACE RECURSE"; Filename: "{app}\trace-recurse.exe"
Name: "{userdesktop}\TRACE RECURSE"; Filename: "{app}\trace-recurse.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"
[Run]
Filename: "{app}\trace-recurse.exe"; Description: "Launch TRACE RECURSE"; Flags: nowait postinstall
