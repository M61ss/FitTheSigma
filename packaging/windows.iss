; Windows installer. Run through packaging/build.py --package, which passes the version.
#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId={{6E1C5B1D-3B0F-4E0E-9C57-2D9B6A1F7C41}
AppName=Plotessa
AppVersion={#Version}
AppVerName=Plotessa {#Version}
AppPublisher=Plotessa contributors
AppPublisherURL=https://github.com/M61ss/Plotessa
AppSupportURL=https://github.com/M61ss/Plotessa/issues
DefaultDirName={autopf}\Plotessa
DefaultGroupName=Plotessa
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Plotessa-{#Version}-windows-setup
SetupIconFile=..\src\plotessa\resources\icon.ico
UninstallDisplayIcon={app}\Plotessa.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"

[CustomMessages]
english.Associate=Open .plotessa projects with Plotessa
italian.Associate=Apri i progetti .plotessa con Plotessa
english.Project=Plotessa project
italian.Project=Progetto di Plotessa

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "associate"; Description: "{cm:Associate}"

[InstallDelete]
; Files of an older version must not mix with the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Plotessa\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Plotessa"; Filename: "{app}\Plotessa.exe"; AppUserModelID: "Plotessa.App"
Name: "{autodesktop}\Plotessa"; Filename: "{app}\Plotessa.exe"; Tasks: desktopicon; AppUserModelID: "Plotessa.App"

[Registry]
Root: HKA; Subkey: "Software\Classes\.plotessa"; ValueType: string; ValueName: ""; ValueData: "Plotessa.Project"; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Plotessa.Project"; ValueType: string; ValueName: ""; ValueData: "{cm:Project}"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Plotessa.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\Plotessa.exe,0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Plotessa.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\Plotessa.exe"" ""%1"""; Tasks: associate

[Run]
Filename: "{app}\Plotessa.exe"; Description: "{cm:LaunchProgram,Plotessa}"; Flags: nowait postinstall skipifsilent
