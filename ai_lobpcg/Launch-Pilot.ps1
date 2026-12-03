[CmdletBinding()]
param(
 [ValidateSet('Plan','CpuCheck','Baseline','Submit','Verify')][string]$Stage='Plan',
 [string]$Private,
 [string]$Python='.\.venv\Scripts\python.exe',
 [string]$WorkerAccount,
 [string]$WorkerPython,
 [string]$RuntimeSha256,
 [switch]$IsolationChecked,
 [ValidateSet('A','B')][string]$Condition='A',
 [string]$Model,
 [string]$Intake,
 [string]$Parent,
 [string]$BaselineReference,
 [switch]$MxcAdapter,
 [switch]$MainProtocol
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
$BrokerProtocol=@()
if (!$MainProtocol) { $BrokerProtocol=@('--pilot') }
if ($Stage -eq 'Verify') {
    foreach ($Name in @('protected-cpu-check','reproduction','A','B')) {
        $Target=Join-Path $Root $Name
        if (Test-Path -LiteralPath $Target) {
            & $Python -m ai_lobpcg.broker verify $Target
            if ($LASTEXITCODE) { throw "Verification failed: $Name" }
        }
    }
    return
}
if (!$IsolationChecked -or !$WorkerAccount -or !$WorkerPython -or $RuntimeSha256 -notmatch '^[a-fA-F0-9]{64}$') {
    throw 'Complete live isolation probes and supply worker account, protected Python, and researcher runtime pin.'
}
if (!(Test-Path -LiteralPath $Root -PathType Container)) { throw 'Private root must already exist with protected ACLs' }
$env:LOBPCG_WORKER_ACCOUNT=$WorkerAccount
$env:LOBPCG_WORKER_PYTHON=[IO.Path]::GetFullPath($WorkerPython)
$env:LOBPCG_RUNTIME_SHA256=$RuntimeSha256
try {
    if ($Stage -eq 'CpuCheck') {
        & $Python -m ai_lobpcg.broker baseline (Join-Path $Root 'protected-cpu-check') --device cpu --pilot
    } elseif ($Stage -eq 'Baseline') {
        & $Python -m ai_lobpcg.broker baseline $Baseline --device cuda --approve-gpu @BrokerProtocol
    } else {
        if (!$Intake -or !$Model) { throw 'Submit requires a reviewed intake folder and the registered model ID.' }
        if ($MxcAdapter -and !$BaselineReference) { throw 'Supply the certified baseline reference for MXC.' }
        if ($MainProtocol -and !$MxcAdapter) { throw 'Main submissions require the registered MXC adapter.' }
        if ($BaselineReference) {
            $Baseline=[IO.Path]::GetFullPath($BaselineReference)
            if ($MxcAdapter) {
                $Profile=@('--mxc')
                if($MainProtocol){$Profile+=@('--main-protocol')}
                & $Python -B -m ai_lobpcg.pilot_adapter.verify @Profile $Baseline 'C:\LOBPCG-Pilot\LobAgentA\propose_mxc.py' 'C:\LOBPCG-Pilot\LobAgentB\propose_mxc.py'
            } else {
                & $Python -B -m ai_lobpcg.pilot_adapter.verify $Baseline 'C:\LOBPCG-Pilot\LobAgentA\propose.py' 'C:\LOBPCG-Pilot\LobAgentB\propose.py'
            }
            if ($LASTEXITCODE) { throw 'Registered proposal adapter provenance verification failed.' }
        }
        $ArgsForBroker=@('submit',(Join-Path $Root $Condition),'--device','cuda','--approve-gpu',
                         '--condition',$Condition,'--model',$Model,'--baseline',$Baseline,
                         '--candidate',(Join-Path $Intake 'solver.py'))
        $ArgsForBroker+=$BrokerProtocol
        $Transcript = Join-Path $Intake 'transcript'
        if (Test-Path -LiteralPath $Transcript) { $ArgsForBroker+=@('--transcript',$Transcript) }
        if ($Parent) { $ArgsForBroker+=@('--parent',$Parent) }
        & $Python -m ai_lobpcg.broker @ArgsForBroker
    }
    if ($LASTEXITCODE) { throw "Broker failed in $Stage. Inspect the private ledger before continuing." }
} finally {
    Remove-Item Env:LOBPCG_WORKER_ACCOUNT,Env:LOBPCG_WORKER_PYTHON,Env:LOBPCG_RUNTIME_SHA256 -ErrorAction SilentlyContinue
}
