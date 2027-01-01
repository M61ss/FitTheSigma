; Windows installer. Run through packaging/build.py --package, which passes the version.
#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId={{6E1C5B1D-3B0F-4E0E-9C57-2D9B6A1F7C41}
AppName=FitTheSigma
AppVersion={#Version}
AppVerName=FitTheSigma {#Version}
AppPublisher=FitTheSigma contributors
AppPublisherURL=https://github.com/M61ss/FitTheSigma
AppSupportURL=https://github.com/M61ss/FitTheSigma/issues
DefaultDirName={autopf}\FitTheSigma
DefaultGroupName=FitTheSigma
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=FitTheSigma-{#Version}-windows-setup
SetupIconFile=..\src\fitthesigma\resources\icon.ico
UninstallDisplayIcon={app}\FitTheSigma.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "italian"; MessagesFile: "compiler:Languages\Italian.isl"

[CustomMessages]
english.Associate=Open .sigma projects with FitTheSigma
italian.Associate=Apri i progetti .sigma con FitTheSigma
english.Project=FitTheSigma project
italian.Project=Progetto di FitTheSigma

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "associate"; Description: "{cm:Associate}"

[InstallDelete]
; Files of an older version must not mix with the new ones.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\FitTheSigma\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\FitTheSigma"; Filename: "{app}\FitTheSigma.exe"; AppUserModelID: "FitTheSigma.App"
Name: "{autodesktop}\FitTheSigma"; Filename: "{app}\FitTheSigma.exe"; Tasks: desktopicon; AppUserModelID: "FitTheSigma.App"

[Registry]
Root: HKA; Subkey: "Software\Classes\.sigma"; ValueType: string; ValueName: ""; ValueData: "FitTheSigma.Project"; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\FitTheSigma.Project"; ValueType: string; ValueName: ""; ValueData: "{cm:Project}"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\FitTheSigma.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\FitTheSigma.exe,0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\FitTheSigma.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FitTheSigma.exe"" ""%1"""; Tasks: associate

[Run]
Filename: "{app}\FitTheSigma.exe"; Description: "{cm:LaunchProgram,FitTheSigma}"; Flags: nowait postinstall skipifsilent
