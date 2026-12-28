[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Private,
    [Parameter(Mandatory)][ValidateRange(1,3)][int]$Pair,
    [Parameter(Mandatory)][ValidateSet('A','B')][string]$Arm,
    [Parameter(Mandatory)][ValidateRange(1,10)][int]$Slot,
    [Parameter(Mandatory)][ValidateSet('RUN','SKIP')][string]$Decision,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$CandidateSha256,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$ParentSha256
)
$ErrorActionPreference = 'Stop'
$researcher = (Get-Content -Raw -LiteralPath 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim()
if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -ne $researcher) {
    throw 'Only the registered researcher can record a campaign review.'
}
$Private = (Resolve-Path -LiteralPath $Private).Path
$root = (Resolve-Path -LiteralPath 'C:\LOBPCG-Pilot\private').Path
if ((Split-Path -Parent $Private) -ne $root -or !(Test-Path -LiteralPath "$Private\campaign-launch-identity.json")) {
    throw 'Use the existing researcher-private campaign directory.'
}
. (Join-Path $PSScriptRoot 'CampaignReviewQueue.ps1')
$Arm = $Arm.ToUpperInvariant()
$path = Get-CampaignReviewPath $Private $Pair $Arm $Slot
$armRoot = Split-Path -Parent $path
$candidate = Join-Path $armRoot ('intake-{0:d3}\solver.py' -f $Slot)
$parent = Join-Path $PSScriptRoot 'vendor\solver.py'
if ($Slot -gt 1) {
    $priorIntake = Join-Path $armRoot ('intake-{0:d3}\solver.py' -f ($Slot - 1))
    $priorSource = Join-Path $armRoot ('proposal-{0:d3}\solver.py' -f ($Slot - 1))
    if ((Test-Path -LiteralPath $priorIntake) -and (Test-Path -LiteralPath $priorSource)) {
        if ((Get-FileHash -LiteralPath $priorSource).Hash -ne (Get-FileHash -LiteralPath $priorIntake).Hash) {
            throw 'Parent custody mismatch.'
        }
        $parent = $priorSource
    }
}
if ((Get-FileHash -LiteralPath $candidate).Hash -ine $CandidateSha256 -or
    (Get-FileHash -LiteralPath $parent).Hash -ine $ParentSha256) {
    throw 'Review hashes must match the protected intake and registered parent.'
}
$receipt = [ordered]@{
    schema = 1
    decision = $Decision.ToUpperInvariant()
    candidate_sha256 = $CandidateSha256.ToLowerInvariant()
    parent_sha256 = $ParentSha256.ToLowerInvariant()
    reviewed_utc = [DateTime]::UtcNow.ToString('o')
}
$temporary = Join-Path $armRoot ('.review-' + [guid]::NewGuid() + '.tmp')
try {
    [IO.File]::WriteAllText($temporary, ($receipt | ConvertTo-Json -Compress))
    [IO.File]::Move($temporary, $path)
} finally {
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
}
Write-Host "Review recorded at $path"
