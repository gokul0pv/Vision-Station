; Setup of Vision Station (the Rust program). Built by package.bat (Inno Setup 6).
; It has an AppId and a folder of its own: the Python version, a folder without a
; setup, is not touched.
; NOT TRIED ON WINDOWS.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppId={{BE0183F2-6002-452F-BE3F-1D38E66AC9F0}
AppName=Vision Station
AppVersion={#AppVersion}
AppVerName=Vision Station {#AppVersion}
AppPublisher=Gokul PV (Flex)
DefaultDirName={autopf}\Vision Station
DefaultGroupName=Vision Station
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\VisionStation.exe
SetupIconFile=..\crates\vs-ui\assets\icon\vision_station.ico
OutputDir=..\dist
OutputBaseFilename=VisionStation-{#AppVersion}-Setup
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1903: the first with the DirectX that DirectML needs
MinVersion=10.0.18362
; admin by default (installs for every user); "Only for me" works without admin
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
CloseApplications=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Dirs]
; the program writes these beside itself: every user may write here, and an
; uninstall keeps them
Name: "{app}\projects"; Permissions: users-modify; Flags: uninsneveruninstall
Name: "{app}\logs"; Permissions: users-modify; Flags: uninsneveruninstall
Name: "{app}\part_library"; Permissions: users-modify; Flags: uninsneveruninstall

[Files]
Source: "..\dist\program\*"; DestDir: "{app}"; Excludes: "\projects,\logs,\part_library"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Vision Station"; Filename: "{app}\VisionStation.exe"
Name: "{group}\Uninstall Vision Station"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Vision Station"; Filename: "{app}\VisionStation.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VisionStation.exe"; Description: "{cm:LaunchProgram,Vision Station}"; Flags: nowait postinstall skipifsilent
