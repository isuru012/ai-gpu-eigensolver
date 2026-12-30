[CmdletBinding()]
param([Parameter(Mandatory)][string]$Private,[Parameter(Mandatory)][string]$SealedHoldout,
      [switch]$ReviewQueue,[switch]$ScreenCandidates)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$Private=[IO.Path]::GetFullPath($Private)
$root=(Resolve-Path -LiteralPath 'C:\LOBPCG-Pilot\private').Path
if ((Split-Path -Parent $Private) -ne $root -or !(Test-Path -LiteralPath "$Private\campaign-launch-identity.json")) {
    throw 'Use the existing researcher-private campaign directory.'
}
if ($ReviewQueue -and $ScreenCandidates) { throw 'Choose one candidate review mode.' }
if ($ScreenCandidates) {
    . (Join-Path $PSScriptRoot 'CampaignReviewQueue.ps1')
    . (Join-Path $PSScriptRoot 'Screen-CampaignReview.ps1')
    Assert-CampaignScreenApproval $Private
    $reviewKey = [Environment]::GetEnvironmentVariable('LOBPCG_REVIEW_API_KEY','Process')
    [Environment]::SetEnvironmentVariable('LOBPCG_REVIEW_API_KEY',$null,'Process')
    if (!$reviewKey) { Write-Warning 'The researcher reviewer API credential is unavailable. Changed candidates will require manual review.' }
    function Read-Host([string]$Prompt) {
        Invoke-CampaignReviewScreen $Private $Prompt $reviewKey
    }
} elseif ($ReviewQueue) {
    . (Join-Path $PSScriptRoot 'CampaignReviewQueue.ps1')
    function Read-Host([string]$Prompt) {
        Wait-CampaignReview $Private $Prompt
    }
}
$reporter=Start-Process -FilePath '.\.venv\Scripts\python.exe' -ArgumentList @(
    '-B','-m','ai_lobpcg.pilot_adapter.campaign_progress',('"' + $Private + '"')) -NoNewWindow -PassThru
try {
    & (Join-Path $PSScriptRoot 'Start-ResearchSession.ps1') -Private $Private -SealedHoldout $SealedHoldout -MainProtocol -Resume -ExecuteMainCampaign
} finally {
    if (!$reporter.HasExited) { $reporter.Kill(); $reporter.WaitForExit() }
    $reporter.Dispose()
    if ($ScreenCandidates) {
        [Environment]::SetEnvironmentVariable('LOBPCG_REVIEW_API_KEY',$reviewKey,'Process')
        Remove-Variable reviewKey
    }
}
