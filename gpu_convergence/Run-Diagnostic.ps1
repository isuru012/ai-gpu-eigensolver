param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('gaussian-trace', 'gaussian-cap900', 'grid-trace', 'grid-cap900',
                 'square-cluster17', 'grid-basic-control', 'grid-basic-neumann')]
    [string]$Experiment,
    [string]$Python = '.\.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$id = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$destination = Join-Path 'artifacts/gpu-convergence' "$Experiment-$id"
Write-Host "Diagnostic directory: $destination"
& $Python -m gpu_convergence.run --experiment $Experiment $destination
exit $LASTEXITCODE
