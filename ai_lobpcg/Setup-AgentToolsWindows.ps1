[CmdletBinding()]
param(
 [ValidateSet('Plan','Discover','Install','Verify')][string]$Stage='Plan',
 [ValidateSet('LobAgentA','LobAgentB')][string]$Account,
 [string]$InstallerPath,
 [string]$CodexArchive,
 [switch]$Record
)
$ErrorActionPreference='Stop'
$Version='0.172.0'
$Asset='codex-package-x86_64-pc-windows-msvc.tar.gz'
$Release="https://github.com/openai/codex/releases/download/rust-v$Version/$Asset"
$BundleSha='b723674d7caf26a3f55121a02d6cad8f3ac8ddf5860747a6edde1c904cf593af'
$PythonSha='678c4d8fb90771baaa5c710b0e9608bc13423e66bd618a8521f8f431dabdf4d7'
if ($Stage -eq 'Plan') {
    [pscustomobject]@{
        accounts=@('LobAgentA','LobAgentB'); python='3.10.6 x64, standard library only'
        python_source='https://www.python.org/ftp/python/3.10.6/python-3.10.6-amd64.exe'
        python_installer_sha256=$PythonSha; codex=$Version; codex_source=$Release
        codex_bundle_sha256=$BundleSha; free_gib=[math]::Round([IO.DriveInfo]::new('C').AvailableFreeSpace/1GB,2)
        python_target='C:\LOBPCG-Pilot\<account>\python3106'
        codex_target="C:\LOBPCG-Pilot\<account>\codex-$Version\bin\codex.exe"
    } | ConvertTo-Json
    return
}
if (!$Account) { throw 'Supply -Account.' }
$Id=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($Id.Name -ine "$env:COMPUTERNAME\$Account" -or ([Security.Principal.WindowsPrincipal]::new($Id)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Use the named non-elevated agent account.' }
$Root="C:\LOBPCG-Pilot\$Account"
$PythonRoot=Join-Path $Root 'python3106'
$CodexRoot=Join-Path $Root "codex-$Version"
$Py=Join-Path $PythonRoot 'python.exe'
$Cli=Join-Path $CodexRoot 'bin\codex.exe'
if ($Stage -eq 'Discover') {
    Get-Command python.exe,py.exe,codex.exe,codex.cmd -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object Name,Source
    $candidates=@($Py,$Cli,"$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "$env:LOCALAPPDATA\Programs\OpenAI\Codex\bin\codex.exe","$env:APPDATA\npm\codex.cmd")
    foreach ($path in $candidates) { [pscustomobject]@{path=$path; present=(Test-Path -LiteralPath $path -PathType Leaf)} }
    if (Get-Command Get-AppxPackage -ErrorAction SilentlyContinue) {
        try { Get-AppxPackage -Name OpenAI.Codex -ErrorAction Stop | Select-Object Name,Version }
        catch { Write-Warning 'Current-user Appx inventory unavailable.' }
    }
    return
}
function Assert-Hash([string]$Path,[string]$Expected) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf) -or (Get-FileHash -LiteralPath $Path).Hash -ine $Expected) {
        throw "Artifact absent or SHA-256 differs: $Path"
    }
}
if ($Stage -eq 'Install') {
    if (!(Test-Path -LiteralPath $Root -PathType Container)) { throw 'The isolated workspace must exist.' }
    if ([IO.DriveInfo]::new('C').AvailableFreeSpace -lt 2GB) { throw 'Allow at least 2 GiB of live staging headroom.' }
    if (!$InstallerPath -or !$CodexArchive) { throw 'Supply both vetted local archives.' }
    $InstallerPath=(Resolve-Path -LiteralPath $InstallerPath).Path
    $CodexArchive=(Resolve-Path -LiteralPath $CodexArchive).Path
    Assert-Hash $InstallerPath $PythonSha
    Assert-Hash $CodexArchive $BundleSha
    $Sig=Get-AuthenticodeSignature -FilePath $InstallerPath
    if ($Sig.Status -ne 'Valid' -or $Sig.SignerCertificate.Subject -notmatch '(?:^|,\s*)CN=Python Software Foundation(?:,|$)') {
        throw 'Official Python installer signature verification failed.'
    }
    foreach($Target in @($PythonRoot,$CodexRoot)){if(Test-Path -LiteralPath $Target){throw "Target already exists: $Target"}}
    $Program=Start-Process -FilePath $InstallerPath -ArgumentList @('/passive','InstallAllUsers=0',
        ('TargetDir="'+$PythonRoot+'"'),'PrependPath=0','Include_launcher=0','Include_pip=0','Include_test=0') -Wait -PassThru -WindowStyle Hidden
    if($Program.ExitCode -ne 0){throw "Python installer returned $($Program.ExitCode)"}
    New-Item -ItemType Directory -Path $CodexRoot | Out-Null
    & tar.exe -xf $CodexArchive -C $CodexRoot
    if ($LASTEXITCODE) { throw 'Official Codex package extraction failed.' }
}
$BundleFiles=@('codex-package.json','bin\codex.exe','bin\codex-code-mode-host.exe','codex-path\rg.exe',
               'codex-resources\codex-command-runner.exe','codex-resources\codex-windows-sandbox-setup.exe')
$BundleHashes=[ordered]@{}
foreach($Name in $BundleFiles){
    $Target=Join-Path $CodexRoot $Name
    if(!(Test-Path -LiteralPath $Target -PathType Leaf)){throw "Bundle file missing: $Target"}
    $BundleHashes[$Name]=(Get-FileHash -LiteralPath $Target).Hash
}
if(!(Test-Path -LiteralPath $Py -PathType Leaf)){throw "Executable missing: $Py"}
$env:Path="$(Split-Path -Parent $Py);$(Split-Path -Parent $Cli);$env:Path"
$env:CODEX_HOME=Join-Path $Root 'codex-home'
$Check="import argparse,json,pathlib,shutil,struct,subprocess,sys,time; assert sys.version_info[:3] == (3,10,6) and struct.calcsize('P') == 8; assert pathlib.Path(shutil.which('codex')).resolve() == pathlib.Path(sys.argv[1]).resolve(); print(sys.version.split()[0])"
$PyVersion=& $Py -I -c $Check $Cli
if($LASTEXITCODE){throw 'Python version, imports or Codex discovery failed.'}
$CliVersion=& $Cli --version
if($LASTEXITCODE -or ($CliVersion | Out-String).Trim() -ne "codex-cli $Version"){throw 'Pinned Codex version check failed.'}
$HelpText=& $Cli exec --help | Out-String
if($LASTEXITCODE){throw 'Codex noninteractive executable check failed.'}
foreach($Option in '--json','--ephemeral','--skip-git-repo-check','--sandbox','--model','--config'){
    if (!$HelpText.Contains($Option)) { throw "Pinned Codex is missing required option: $Option" }
}
& $Py -I (Join-Path $Root 'propose.py') --help | Out-Null
if($LASTEXITCODE){throw 'Proposal adapter entry point failed.'}
$Evidence=[ordered]@{
    account=$Account; python_path=$Py; python_version=$PyVersion; python_exe_sha256=(Get-FileHash $Py).Hash
    codex_path=$Cli; codex_version=$CliVersion; codex_exe_sha256=(Get-FileHash $Cli).Hash
    expected_python_installer_sha256=$PythonSha; expected_codex_bundle_sha256=$BundleSha
    codex_release=$Release; codex_bundle_files_sha256=$BundleHashes; result='Offline executable checks passed'
}
if($Record){
    $RecordPath=Join-Path $Root ('agent-tools-'+[guid]::NewGuid().ToString('N')+'.json')
    $Evidence | ConvertTo-Json | Set-Content -LiteralPath $RecordPath -Encoding utf8
    "Receipt: $RecordPath"
}
$Evidence | ConvertTo-Json
