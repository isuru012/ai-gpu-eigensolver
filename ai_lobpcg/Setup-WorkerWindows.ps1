[CmdletBinding()]
param([ValidateSet('Plan','Install','Packages','Verify')][string]$Stage='Plan',
      [string]$InstallerPath,[string]$StagingDirectory)
$ErrorActionPreference='Stop'
$Root='C:\LOBPCG-Pilot\LobWorker'
$Base=Join-Path $Root 'python3106'
$Venv=Join-Path $Root 'worker-venv'
$Py=Join-Path $Venv 'Scripts\python.exe'
$Pins=Join-Path $PSScriptRoot 'worker-pypi-requirements.txt'
$TorchIndex='https://download.pytorch.org/whl/cu126'
$Url='https://www.python.org/ftp/python/3.10.6/python-3.10.6-amd64.exe'
$Free=[IO.DriveInfo]::new('C').AvailableFreeSpace
if ($Stage -eq 'Plan') {
    [pscustomobject]@{WorkerPython=$Py; PythonSource=$Url; TorchIndex=$TorchIndex; PyPI='https://pypi.org/simple'; FreeGiB=[math]::Round($Free/1GB,2); RequiredStagingGiB=10}
    return
}
$Id=[Security.Principal.WindowsIdentity]::GetCurrent()
if ($Id.Name -ine "$env:COMPUTERNAME\LobWorker" -or ([Security.Principal.WindowsPrincipal]::new($Id)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Use a non-elevated LobWorker shell.' }
function Invoke-Python([string]$Exe,[string[]]$Options) {
    & $Exe @Options
    if ($LASTEXITCODE) { throw "Worker Python command failed ($LASTEXITCODE)" }
}
if ($Stage -eq 'Install') {
    if ($Free -lt 10GB) { throw 'Staging requires at least 10 GiB free.' }
    foreach ($Path in @($Base,$Venv)) {
        if (Test-Path -LiteralPath $Path) { throw "Target already exists: $Path" }
    }
    $Work=Join-Path $Root ('install-'+[guid]::NewGuid().ToString('N'))
    $Wheels=Join-Path $Work 'wheels'
    New-Item -ItemType Directory -Path $Wheels -Force | Out-Null
    $Installer=Join-Path $Work 'python-3.10.6-amd64.exe'
    if ($InstallerPath) {
        Copy-Item -LiteralPath $InstallerPath -Destination $Installer
    } else {
        & curl.exe --fail --silent --show-error --proto '=https' --max-time 120 --output $Installer $Url
        if ($LASTEXITCODE) { throw "Download from python.org failed ($LASTEXITCODE)." }
    }
    $Sig=Get-AuthenticodeSignature -FilePath $Installer
    if ($Sig.Status -ne 'Valid' -or $Sig.SignerCertificate.Subject -notmatch '(?:^|,\s*)CN=Python Software Foundation(?:,|$)' -or
        (Get-FileHash -LiteralPath $Installer -Algorithm MD5).Hash -ine '8f46453e68ef38e5544a76d84df3994c') {
        throw 'Installer signature, publisher or official digest did not match.'
    }
    @{url=$Url; sha256=(Get-FileHash -LiteralPath $Installer).Hash; signer=$Sig.SignerCertificate.Subject} |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Work 'installer.json') -Encoding utf8
    $Process=Start-Process -FilePath $Installer -ArgumentList @('/passive','InstallAllUsers=0',
        ('TargetDir="'+$Base+'"'),'PrependPath=0','Include_launcher=0','Include_test=0') -Wait -PassThru -WindowStyle Hidden
    if ($Process.ExitCode -ne 0) { throw "Installer exited $($Process.ExitCode)." }
    Invoke-Python (Join-Path $Base 'python.exe') @('-I','-m','venv',$Venv)
}
if ($Stage -eq 'Packages') {
    if (!$StagingDirectory) { throw 'Supply the existing install directory with -StagingDirectory.' }
    $Work=(Resolve-Path -LiteralPath $StagingDirectory).Path
    if ((Split-Path -Parent $Work) -ine $Root -or (Split-Path -Leaf $Work) -notmatch '^install-[0-9a-f]{32}$') {
        throw 'Staging must be an install directory directly inside the worker workspace.'
    }
    $Receipt=Get-Content -Raw -LiteralPath (Join-Path $Work 'installer.json') | ConvertFrom-Json
    if ($Receipt.url -ne $Url -or
        (Get-FileHash -LiteralPath (Join-Path $Work 'python-3.10.6-amd64.exe')).Hash -ne $Receipt.sha256) {
        throw 'Existing installer does not match its receipt.'
    }
    $Wheels=Join-Path $Work 'wheels'
    if (!(Test-Path -LiteralPath $Py -PathType Leaf) -or !(Test-Path -LiteralPath $Wheels -PathType Container)) {
        throw 'Existing Python venv or wheel staging is missing.'
    }
}
if ($Stage -in @('Install','Packages')) {
    $Pip=@('-I','-m','pip','--isolated','--disable-pip-version-check','--no-cache-dir')
    $OldPipConfig=$env:PIP_CONFIG_FILE
    $env:PIP_CONFIG_FILE='NUL'
    try {
        Invoke-Python $Py ($Pip+@('download','--index-url','https://pypi.org/simple','--no-deps','--only-binary=:all:',
                                '--dest',$Wheels,'-r',$Pins))
        Invoke-Python $Py ($Pip+@('download','--index-url',$TorchIndex,'--no-deps','--only-binary=:all:',
                                '--dest',$Wheels,'torch==2.11.0+cu126'))
        $TorchWheel=Join-Path $Wheels 'torch-2.11.0+cu126-cp310-cp310-win_amd64.whl'
        if (!(Test-Path -LiteralPath $TorchWheel -PathType Leaf)) { throw 'Expected official Windows wheel missing.' }
        Get-ChildItem -LiteralPath $Wheels -Filter '*.whl' -File | ForEach-Object {
            [pscustomobject]@{file=$_.Name; sha256=(Get-FileHash -LiteralPath $_.FullName).Hash; bytes=$_.Length;
                index=if ($_.FullName -eq $TorchWheel) {$TorchIndex} else {'https://pypi.org/simple'}}
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Work 'wheel-manifest.json') -Encoding utf8
        Invoke-Python $Py ($Pip+@('install','--no-index','--find-links',$Wheels,'--no-deps','-r',$Pins,$TorchWheel))
    } finally { $env:PIP_CONFIG_FILE=$OldPipConfig }
}
Invoke-Python $Py @('-I','-m','pip','--disable-pip-version-check','check')
$Result=& $Py -I (Join-Path $PSScriptRoot 'verify_worker.py') $Base $Pins
if ($LASTEXITCODE) { throw 'Worker imports or provenance check failed.' }
$Result
if ($Stage -in @('Install','Packages')) { $Result | Set-Content -LiteralPath (Join-Path $Work 'verified-worker.json') -Encoding utf8 }
"Pilot worker Python: $Py"
