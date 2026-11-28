[CmdletBinding()]
param(
 [ValidateSet('Plan','Baseline','Submit','Verify')][string]$Stage='Plan',
 [string]$Private,
 [string]$Python='.\.venv\Scripts\python.exe',
 [string]$WorkerAccount,
 [string]$WorkerPython,
 [switch]$IsolationChecked,
 [ValidateSet('A','B')][string]$Condition='A',
 [string]$Model,
 [string]$Intake,
 [string]$Parent
)
$ErrorActionPreference='Stop'
if ($Stage -eq 'Plan') {
    Get-Content -Raw ai_lobpcg/protocol.json
    'Pilot override: seed 71, 1 warmup + 2 measurements per workload, 2 slots and 300 GPU-stage seconds per arm.'
    'Upstream/local reproduction: 18 calls. Four candidate slots: at most 36 calls. No CLI inference in this launcher.'
    return
}
if (!$Private) { throw 'Supply -Private as the ACL-protected researcher path.' }
$Root=[IO.Path]::GetFullPath($Private)
$Baseline=Join-Path $Root 'reproduction'
if ($Stage -eq 'Verify') {
    foreach ($Name in @('reproduction','A','B')) {
        $Target=Join-Path $Root $Name
        if (Test-Path -LiteralPath $Target) {
            & $Python -m ai_lobpcg.broker verify $Target
            if ($LASTEXITCODE) { throw "Verification failed: $Name" }
        }
    }
    return
}
if (!$IsolationChecked -or !$WorkerAccount -or !$WorkerPython) {
    throw 'Complete the Windows isolation probes and supply -IsolationChecked, -WorkerAccount and -WorkerPython.'
}
if (!(Test-Path -LiteralPath $Root -PathType Container)) { throw 'Private root must already exist with protected ACLs' }
$env:LOBPCG_WORKER_ACCOUNT=$WorkerAccount
$env:LOBPCG_WORKER_PYTHON=[IO.Path]::GetFullPath($WorkerPython)
try {
    if ($Stage -eq 'Baseline') {
        & $Python -m ai_lobpcg.broker baseline $Baseline --device cuda --approve-gpu --pilot
    } else {
        if (!$Intake -or !$Model) { throw 'Submit requires a reviewed intake folder and the registered model ID.' }
        $ArgsForBroker=@('submit',(Join-Path $Root $Condition),'--device','cuda','--approve-gpu','--pilot',
                         '--condition',$Condition,'--model',$Model,'--baseline',$Baseline,
                         '--candidate',(Join-Path $Intake 'solver.py'))
        $Transcript = Join-Path $Intake 'transcript'
        if (Test-Path -LiteralPath $Transcript) { $ArgsForBroker+=@('--transcript',$Transcript) }
        if ($Parent) { $ArgsForBroker+=@('--parent',$Parent) }
        & $Python -m ai_lobpcg.broker @ArgsForBroker
    }
    if ($LASTEXITCODE) { throw "Broker failed in $Stage. Inspect the private ledger before continuing." }
} finally {
    Remove-Item Env:LOBPCG_WORKER_ACCOUNT,Env:LOBPCG_WORKER_PYTHON -ErrorAction SilentlyContinue
}
