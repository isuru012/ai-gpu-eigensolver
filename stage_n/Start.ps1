[CmdletBinding()]
param(
    [ValidateSet('Prepare','Plan','Start','Resume','Pause','Recover','Verify','Checkpoint','TransportPlan')][string]$Stage='Plan',
    [switch]$WorkerStopped,
    [string]$OfflineRoot=''
)
$ErrorActionPreference='Stop'
$stageNRepo=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $stageNRepo
$python=Join-Path $stageNRepo '.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$private='C:\LOBPCG-Pilot\private'
$liveRoot=Join-Path $private 'phase3-stage-n-v1'
if ($OfflineRoot -and $Stage -notin @('Prepare','Plan','Verify')) {throw 'OfflineRoot cannot launch inference or GPU work'}
if ($Stage -in @('Prepare','Start','Resume','Recover','Checkpoint') -and !$OfflineRoot) {
    foreach ($path in @($private,$liveRoot)) {
        if (!(Test-Path -LiteralPath $path)) {continue}
        if ((Get-Item -LiteralPath $path).Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Unexpected private path reparse point'}
        $access=(Get-Acl -LiteralPath $path).Access
        foreach ($account in 'LobAgentA','LobAgentB','LobWorker') {
            if (!($access | Where-Object {
                $_.IdentityReference.Value -ieq "$env:COMPUTERNAME\$account" -and
                $_.AccessControlType -eq 'Deny' -and
                ($_.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -eq
                [Security.AccessControl.FileSystemRights]::FullControl
            })) {throw 'Private campaign deny ACL failed'}
        }
    }
}
if ($Stage -notin @('Start','Resume','TransportPlan')) {
    $flags=@()
    if ($WorkerStopped) {$flags+=@('--worker-stopped')}
    if ($OfflineRoot) {$flags+=@('--root',$OfflineRoot)}
    & $python -B -u -m stage_n.live $Stage.ToLowerInvariant() @flags
    exit $LASTEXITCODE
}

# Bind the previously reviewed Stage J transport byte-for-byte, then replace
# only the campaign namespace, slot grammar, proposal adapter path and entry.
$path=Join-Path $stageNRepo 'stage_j_execution/Start.ps1'
if ((Get-FileHash $path -Algorithm SHA256).Hash -cne '074644122517007F1226FEEC5C3FFD79B807EB2E975C38C9AA39696017D602E2') {
    throw 'Pinned Stage J transport changed'
}
$source=[IO.File]::ReadAllText($path)
function Replace-Once([string]$old,[string]$new) {
    if ([regex]::Matches($script:source,[regex]::Escape($old)).Count -ne 1) {
        throw 'Stage J transport adaptation landmark changed'
    }
    $script:source=$script:source.Replace($old,$new)
}
Replace-Once '$repo=Split-Path -Parent $PSScriptRoot' '$repo=$stageNRepo'
Replace-Once 'C:\LOBPCG-Pilot\private\phase3-stage-j-holdout-v1' 'C:\LOBPCG-Pilot\private\phase3-stage-n-v1'
Replace-Once 'C:\LOBPCG-Pilot\private\phase3-stage-j-v3' 'C:\LOBPCG-Pilot\private\phase3-stage-n-v1'
Replace-Once '@(''proposals'',''canaries'')' '@(''proposals'')'
Replace-Once '^(canary-(runtime_only|correctness_aware)(-\d{3})?|t[12]-r[1-4]-(runtime_only|correctness_aware))$' '^b[1-3]-r[1-8]-(runtime_only|correctness_aware)$'
Replace-Once '(Join-Path $PSScriptRoot ''proposal.py'')' '(Join-Path $repo ''stage_j_execution/proposal.py'')'
$source=$source.Replace('stage_j_execution.live','stage_n.live').Replace("('stage-j-' +","('stage-n-' +")
$transport=[scriptblock]::Create($source)
if ($Stage -eq 'TransportPlan') {
    Write-Host 'Pinned Stage J broker adapted and parsed. No credentials or live work requested.'
    exit 0
}
& $transport -Stage $Stage

