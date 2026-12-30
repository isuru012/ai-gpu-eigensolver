[CmdletBinding()]
param([ValidateSet('Plan','Run','Verify')][string]$Stage='Plan',[ValidateRange(15,240)][int]$Minutes=90)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='0'
$Py='.\.venv\Scripts\python.exe'
$Plan='stage-l-work/plans/3060ti-cost-only.json'
$Run='stage-l-work/runs/3060ti-cost-only'
$live=@()
if ($Stage -ne 'Verify') {$live=@('--live')}
& $Py -B -m stage_l_ablation.preflight stage-l-work $Plan 3060ti stage_l_ablation/local-registration.json @live
if($LASTEXITCODE){throw 'Ablation readiness gate failed'}
if($Stage -eq 'Plan'){exit 0}
if($Stage -eq 'Verify'){
 & $Py -B -m stage_l.run verify $Plan $Run
 exit $LASTEXITCODE
}
if(Test-Path -LiteralPath (Join-Path $Run 'PAUSE')){
 Rename-Item -LiteralPath (Join-Path $Run 'PAUSE') -NewName ('pause-'+[guid]::NewGuid().ToString('N'))
}
$cutoff=[DateTimeOffset]::UtcNow.AddMinutes($Minutes).ToUnixTimeSeconds()
& $Py -B -u -m stage_l.run run $Plan $Run --deadline $cutoff
if($LASTEXITCODE){throw 'Worker stopped; preserve the reservation and inspect its log'}
$sealed=@(Get-ChildItem -Path "$Run/batch-*/manifest.json" -ErrorAction SilentlyContinue).Count
if($sealed -eq 24){
 & $Py -B -m stage_l.run verify $Plan $Run
 exit $LASTEXITCODE
}
Write-Host "$sealed/24 batches sealed; review the terminal batch and resume with the same command."
