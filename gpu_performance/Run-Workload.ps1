param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('gaussian', 'laplacian')]
    [string]$Config,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[a-z0-9][a-z0-9-]*$')]
    [string]$Case,
    [string]$Python = '.\.venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$runId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$outputDir = Join-Path 'artifacts/gpu-manual' "$Case-$runId"
Write-Host "Results directory: $outputDir"
& $Python -m gpu_performance.run --config $Config --case $Case $outputDir
exit $LASTEXITCODE
