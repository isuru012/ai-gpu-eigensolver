[CmdletBinding()]
param(
    [string]$Output,
    [string]$Python = '.\.venv\Scripts\python.exe',
    [string]$Data = 'artifacts/application-inputs',
    [string]$Original = 'artifacts/gpu-application/fashion2048-f7db3112ea03462f9d126743fffc4f92',
    [string]$Recovery = 'artifacts/gpu-application/fashion2048-recovery-b5cee6a8e61a442f80068893d1cfc589',
    [switch]$Plan,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
function Invoke-Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed ($LASTEXITCODE): $args" }
}

$Design = Invoke-Python -m gpu_application.run --dense --plan | Out-String | ConvertFrom-Json
if ($Plan) {
    $Design | ConvertTo-Json -Depth 20
    $HostFree = Invoke-Python -c 'from gpu_performance.run import free_host_bytes; print(free_host_bytes())'
    "Live available host bytes: $HostFree"
    & nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv
    if ($LASTEXITCODE -ne 0) { throw 'Unable to query live GPU memory' }
    return
}
if (!$Output) { throw 'Supply -Output or -Plan' }
if ($Resume) {
    if (!(Test-Path -LiteralPath (Join-Path $Output 'campaign.json'))) { throw 'Missing campaign metadata' }
} elseif (Test-Path -LiteralPath $Output) {
    throw 'Output exists. Use a fresh directory or explicit -Resume.'
}
Invoke-Python -m gpu_application.run --case fashion2048 --mode verify $Original
Invoke-Python -m gpu_application.run --case fashion2048 --mode verify $Recovery

$RecoveryRows = Get-Content -LiteralPath (Join-Path $Recovery 'attempts.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
foreach ($Candidate in @('recovery-tight','recovery-tight-padded')) {
    if (!($RecoveryRows | Where-Object { $_.candidate.id -eq $Candidate -and $_.status -eq 'VALID' -and $_.validation_status -eq 'PASS' })) {
        throw "Missing valid recovery evidence for $Candidate"
    }
}

$Identity = [ordered]@{
    original = (Get-FileHash -LiteralPath (Join-Path $Original 'manifest.json')).Hash
    recovery = (Get-FileHash -LiteralPath (Join-Path $Recovery 'manifest.json')).Hash
    design = (Get-FileHash -LiteralPath 'gpu_application/dense.json').Hash
    data = (Resolve-Path -LiteralPath $Data).Path
}
$Metadata = Join-Path $Output 'campaign.json'
$IdentityJson = $Identity | ConvertTo-Json
if ($Resume) {
    if ((Get-Content -Raw -LiteralPath $Metadata).Trim() -ne $IdentityJson.Trim()) {
        throw 'Campaign inputs changed'
    }
} else {
    New-Item -ItemType Directory -Path $Output | Out-Null
    $IdentityJson | Set-Content -LiteralPath $Metadata -Encoding utf8
}

function Invoke-Case([string]$Case, [string]$Mode, [string[]]$Extra) {
    $Path = Join-Path $Output $Case
    $RunArgs = @('-m','gpu_application.run','--dense','--case',$Case,'--mode',$Mode,'--data',$Data)
    $RunArgs += $Extra
    if (Test-Path -LiteralPath $Path) { $RunArgs += '--resume' }
    Invoke-Python @RunArgs $Path
    Invoke-Python -m gpu_application.run --dense --case $Case --mode verify $Path
}

function Update-Inventory {
    $Entries = foreach ($Case in @($Design.config.development) + @($Design.config.heldout)) {
        $Dir = Join-Path $Output $Case
        $Manifest = Join-Path $Dir 'manifest.json'
        if (Test-Path -LiteralPath $Manifest) {
            [ordered]@{ case = $Case; manifest = "$Case/manifest.json"; sha256 = (Get-FileHash -LiteralPath $Manifest).Hash.ToLowerInvariant() }
        }
    }
    $Index = Join-Path $Output 'dataset-index.json'
    ConvertTo-Json -InputObject @($Entries) -Depth 5 | Set-Content -LiteralPath "$Index.tmp" -Encoding utf8
    Move-Item -LiteralPath "$Index.tmp" -Destination $Index -Force
}

try {
    foreach ($Case in $Design.config.development) {
        $Extra = @()
        if ($Case -eq 'fashion2048') { $Extra = @('--recovery-source',$Recovery) }
        Invoke-Case $Case 'tune' $Extra
        $SelectionPath = Join-Path (Join-Path $Output $Case) 'selection.json'
        if (!(Test-Path -LiteralPath $SelectionPath)) { throw "$Case did not complete qualification and confirmation" }
        $Selection = Get-Content -Raw -LiteralPath $SelectionPath | ConvertFrom-Json
        if (!$Selection.winner) { throw "$Case has no confirmed valid reference and winner" }
        if ($Case -eq 'fashion2048') {
            foreach ($Anchor in $Design.config.anchors) {
                if (!($Selection.scores | Where-Object { $_.candidate -eq $Anchor -and $_.valid -eq 6 -and $_.attempts -eq 6 })) {
                    throw "$Anchor did not pass all six fresh Fashion-MNIST 2048 measurements"
                }
            }
        }
    }

    $TrainingSelection = Join-Path $Output 'fashion4096/selection.json'
    $Winner = (Get-Content -Raw -LiteralPath $TrainingSelection | ConvertFrom-Json).winner
    $FrozenPath = Join-Path $Output 'frozen-fashion.json'
    $Frozen = [ordered]@{
        candidate = $Winner
        development = 'fashion4096/selection.json'
        selection_sha256 = (Get-FileHash -LiteralPath $TrainingSelection).Hash
    } | ConvertTo-Json
    if (Test-Path -LiteralPath $FrozenPath) {
        if ((Get-Content -Raw -LiteralPath $FrozenPath).Trim() -ne $Frozen.Trim()) { throw 'Frozen selection changed' }
    } else {
        $Frozen | Set-Content -LiteralPath $FrozenPath -Encoding utf8
    }
    $Heldout = $Design.config.heldout
    Invoke-Case $Heldout 'heldout' @('--candidate',$Winner)
    $Expected = if ($Winner -eq $Design.config.reference) { 6 } else { 12 }
    $Rows = Get-Content -LiteralPath (Join-Path $Output "$Heldout/attempts.jsonl") | ForEach-Object { $_ | ConvertFrom-Json }
    $Completed = @($Rows | Where-Object { $_.stage -eq 'heldout' -and $_.phase -eq 'measurement' -and $_.status -ne 'INTERRUPTED' })
    if ($Completed.Count -ne $Expected) { throw 'Held-out qualification or evaluation did not complete' }
    $Completed | Group-Object -Property status | Select-Object Name, Count
} finally {
    Update-Inventory
}
