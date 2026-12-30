[CmdletBinding()]
param(
    [ValidateSet('Plan','Run','Verify','Reconcile')][string]$Stage='Plan',
    [string]$Root='stage-m-work/prepared-v2',
    [ValidateRange(15,240)][int]$Minutes=45,
    [switch]$WorkerStopped
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='0'
$Py='./.venv/Scripts/python.exe'
if($Stage -eq 'Reconcile' -and -not $WorkerStopped){throw 'Confirm the worker and descendants have exited.'}
$Flags=@()
if($WorkerStopped){$Flags+=@('--worker-stopped')}
& $Py -B -u -m stage_m.run $Stage.ToLowerInvariant() $Root --minutes $Minutes @Flags
if($LASTEXITCODE){throw "Stage M $Stage failed. Preserve the checkpoint and inspect the log."}

