[CmdletBinding()]
param([ValidateSet('Plan','Apply')][string]$Stage='Plan',
      [ValidateSet('runtime-v1','runtime-v2')][string]$RuntimeName='runtime-v1')
$ErrorActionPreference='Stop'
$Pilot='C:\LOBPCG-Pilot'
$Source=Join-Path $Pilot 'LobWorker'
$Root=Join-Path $Pilot $RuntimeName
$Repo=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ResearchPy=Join-Path $Repo '.venv\Scripts\python.exe'
$NewPy=Join-Path $Root 'venv\Scripts\python.exe'
if ($Stage -eq 'Plan') {
    [pscustomobject]@{ source=$Source; target=$Root; worker_python=$NewPy;
        worker='RX on new tree only'; agents='explicit deny on new tree'; existing_acl_changes='none';
        rollback='stop using new runtime and retain it for review'; free_gib=[math]::Round([IO.DriveInfo]::new('C').AvailableFreeSpace/1GB,2) } |
        ConvertTo-Json
    return
}
$Identity=[Security.Principal.WindowsIdentity]::GetCurrent()
if (!([Security.Principal.WindowsPrincipal]::new($Identity)).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Apply requires an elevated researcher shell.' }
$ResearcherSid=(Get-Content -Raw -LiteralPath (Join-Path $Pilot '.lobpcg-pilot-researcher-sid')).Trim()
if ($ResearcherSid -ne $Identity.User.Value) { throw 'Unexpected researcher identity.' }
if (Test-Path -LiteralPath $Root) { throw 'Immutable runtime destination already exists.' }
if ([IO.DriveInfo]::new('C').AvailableFreeSpace -lt 8GB) { throw 'Reserve 8 GiB for the trusted copy and evidence.' }
$PilotItem=Get-Item -LiteralPath $Pilot -Force
if ($PilotItem.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Pilot parent is a reparse point.' }
$Allowed=@($ResearcherSid,'S-1-5-32-544','S-1-5-18')
$ParentAcl=Get-Acl -LiteralPath $Pilot
if (!$ParentAcl.AreAccessRulesProtected -or
    $ParentAcl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $Allowed -or
    ($ParentAcl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]) |
    Where-Object { $_.AccessControlType -eq 'Allow' -and $_.IdentityReference.Value -notin $Allowed })) {
    throw 'Pilot parent has unexpected ACL entries or owner.'
}
function Invoke-ResearchPython([string[]]$Arguments) {
    & $ResearchPy @Arguments
    if($LASTEXITCODE){throw "CPU verification failed ($LASTEXITCODE)"}
}
$OriginalPy=Join-Path $Source 'worker-venv\Scripts\python.exe'
$Pins=Join-Path $PSScriptRoot 'worker-pypi-requirements.txt'
& $OriginalPy -I -B (Join-Path $PSScriptRoot 'verify_worker.py') (Join-Path $Source 'python3106') $Pins
if($LASTEXITCODE){throw 'Existing worker environment no longer verifies.'}
foreach($Name in 'python3106','worker-venv'){
    Invoke-ResearchPython @('-I',(Join-Path $PSScriptRoot 'runtime_integrity.py'),'audit',(Join-Path $Source $Name))
}
New-Item -ItemType Directory -Path $Root | Out-Null
function Set-RuntimeAcl {
    & icacls.exe @args | Out-Null
    if($LASTEXITCODE){throw "ACL command failed: $($args[0])"}
}
Set-RuntimeAcl $Root /inheritance:r /grant:r "*${ResearcherSid}:(OI)(CI)F" '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F'
Set-RuntimeAcl $Root /setowner "*$ResearcherSid"
foreach($Pair in @(@('python3106','base'),@('worker-venv','venv'))){
    & robocopy.exe (Join-Path $Source $Pair[0]) (Join-Path $Root $Pair[1]) /E /COPY:DAT /DCOPY:DAT /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS
    if($LASTEXITCODE -ge 8){throw "Copy failed: $($Pair[0])"}
}
$Cfg=Join-Path $Root 'venv\pyvenv.cfg'
$CfgText=Get-Content -LiteralPath $Cfg -Raw
if ([regex]::Matches($CfgText,'(?mi)^home\s*=.*$').Count -ne 1){throw 'Unexpected copied venv configuration'}
$CfgText=[regex]::Replace($CfgText,'(?mi)^home\s*=.*$',('home = '+(Join-Path $Root 'base')))
$CfgText=[regex]::Replace($CfgText,'(?mi)^executable\s*=.*$',('executable = '+(Join-Path $Root 'base\python.exe')))
[IO.File]::WriteAllText($Cfg,$CfgText.TrimEnd()+[Environment]::NewLine)
$Harness=Join-Path $Root 'harness'
New-Item -ItemType Directory -Path $Harness | Out-Null
foreach($Name in 'worker.py','verify_worker.py','worker-pypi-requirements.txt'){
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $Name) -Destination $Harness
}
$Canary=Join-Path $Root 'permission-canary'
New-Item -ItemType Directory -Path $Canary | Out-Null
New-Item -ItemType Directory -Path (Join-Path $Canary 'rename-me') | Out-Null
Set-Content -LiteralPath (Join-Path $Canary 'read-me.txt') -Value 'runtime canary'
Set-Content -LiteralPath (Join-Path $Canary 'delete-me.txt') -Value 'runtime canary'
Set-RuntimeAcl $Root /setowner "*$ResearcherSid" /T
$WorkerSid=(Get-LocalUser -Name LobWorker).SID.Value
Set-RuntimeAcl $Root /grant:r "*${WorkerSid}:(OI)(CI)RX"
foreach($Name in 'LobAgentA','LobAgentB'){
    $Sid=(Get-LocalUser -Name $Name).SID.Value
    Set-RuntimeAcl $Root /deny "*${Sid}:(OI)(CI)F"
}
& $NewPy -I -B (Join-Path $Harness 'verify_worker.py') (Join-Path $Root 'base') (Join-Path $Harness 'worker-pypi-requirements.txt')
if($LASTEXITCODE){throw 'Protected Python relocation failed verification; do not use this copy.'}
Invoke-ResearchPython @('-I',(Join-Path $PSScriptRoot 'runtime_integrity.py'),'seal',$Root)
"WorkerPython: $NewPy"
