[CmdletBinding()]
param([ValidateSet('Plan')][string]$Stage='Plan')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repo
try {
    & (Join-Path $repo '.venv\Scripts\python.exe') -B -m precision_policy_search.experiment plan
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
