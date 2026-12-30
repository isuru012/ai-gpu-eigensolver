function Get-CampaignReviewPath([string]$Campaign, [int]$Pair, [string]$Arm, [int]$Slot) {
    Join-Path $Campaign ('pair-{0:d2}\{1}\review-{2:d3}.json' -f $Pair,$Arm,$Slot)
}

function Get-CampaignReviewDecision([string]$Path, [string]$Candidate, [string]$Parent) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $receipt = Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json -ErrorAction Stop
    if ($receipt.schema -ne 1 -or $receipt.decision -cnotin @('RUN','SKIP') -or
        $receipt.candidate_sha256 -ine (Get-FileHash -LiteralPath $Candidate).Hash -or
        $receipt.parent_sha256 -ine (Get-FileHash -LiteralPath $Parent).Hash) {
        throw 'Queued review does not match the candidate and its registered parent. Resume in manual review mode.'
    }
    return [string]$receipt.decision
}

function Get-CampaignReviewRequest([string]$Campaign, [string]$Prompt) {
    $prefix = 'Review private candidate ' + [regex]::Escape($Campaign) +
        '\\pair-(0[1-3])\\([AB])\\intake-(00[1-9]|010)\\solver\.py'
    if ($Prompt -cnotmatch ('^(' + $prefix + ') against (.+)\. Enter RUN, SKIP or EXIT$')) {
        return
    }
    @{
        Candidate = $Matches[1].Substring('Review private candidate '.Length)
        Pair = [int]$Matches[2]
        Arm = $Matches[3]
        Slot = [int]$Matches[4]
        Parent = $Matches[5]
    }
}

function Wait-CampaignReview([string]$Campaign, [string]$Prompt) {
    $request = Get-CampaignReviewRequest $Campaign $Prompt
    if (!$request) { return Microsoft.PowerShell.Utility\Read-Host -Prompt $Prompt }
    $candidate = $request.Candidate
    $pair = $request.Pair
    $arm = $request.Arm
    $slot = $request.Slot
    $parent = $request.Parent
    $receipt = Get-CampaignReviewPath $Campaign $pair $arm $slot
    Write-Host "Waiting for researcher review for pair $pair, arm $arm, slot $slot."
    Write-Host "Candidate $candidate"
    Write-Host "Parent    $parent"
    $candidateHash = (Get-FileHash -LiteralPath $candidate).Hash
    $parentHash = (Get-FileHash -LiteralPath $parent).Hash
    $reviewScript = (Join-Path $PSScriptRoot 'Set-CampaignCandidateReview.ps1').Replace("'", "''")
    $campaignArgument = $Campaign.Replace("'", "''")
    Write-Host "After reviewing both files, record the decision in a second researcher terminal."
    Write-Host "& '$reviewScript' -Private '$campaignArgument' -Pair $pair -Arm $arm -Slot $slot -CandidateSha256 $candidateHash -ParentSha256 $parentHash -Decision RUN"
    Write-Host 'Use SKIP instead of RUN to reject the candidate.'
    while ($true) {
        $decision = Get-CampaignReviewDecision $receipt $candidate $parent
        if ($decision) {
            Write-Host "Recorded $decision review for pair $pair, arm $arm, slot $slot."
            return $decision
        }
        Start-Sleep -Seconds 2
    }
}
