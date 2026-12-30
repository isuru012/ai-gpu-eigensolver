[CmdletBinding()]
param([ValidateSet('Plan','Run','Verify')][string]$Stage='Plan',[ValidateRange(15,240)][int]$Minutes=90)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='0'
$Py='.\.venv\Scripts\python.exe'
$Plan='stage-l-work/plans/3060ti-full.json'
$Run='stage-l-work/runs/3060ti-full'
if (!(Test-Path -LiteralPath $Plan)) {throw 'Registered local plan required'}
if ($Stage -eq 'Verify') {
    & $Py -B -m stage_l.run verify $Plan $Run
    exit $LASTEXITCODE
}
& $Py -B -m stage_l_analysis.preflight
if($LASTEXITCODE){throw 'Stage L readiness failed'}
if ($Stage -eq 'Plan') {exit 0}
if (Test-Path -LiteralPath (Join-Path $Run 'PAUSE')) {
    Rename-Item -LiteralPath (Join-Path $Run 'PAUSE') -NewName ('pause-'+[guid]::NewGuid().ToString('N'))
}
$cutoff=[DateTimeOffset]::UtcNow.AddMinutes($Minutes).ToUnixTimeSeconds()
& $Py -B -u -m stage_l.run run $Plan $Run --deadline $cutoff
if($LASTEXITCODE){throw 'Runner stopped. Preserve the reservation and inspect the worker log.'}
$sealed=@(Get-ChildItem -Path "$Run/batch-*/manifest.json" -ErrorAction SilentlyContinue).Count
if($sealed -eq 60){
    & $Py -B -m stage_l.run verify $Plan $Run
    exit $LASTEXITCODE
}
Write-Host "$sealed/60 batches sealed. Resume with the same command after reviewing the latest batch."
