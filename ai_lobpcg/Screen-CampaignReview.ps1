function Get-CampaignScreenFiles {
    'CANDIDATE_REVIEW_AMENDMENT.md','Resume-ResearchSessionWithProgress.ps1',
    'CampaignReviewQueue.ps1','Screen-CampaignReview.ps1','Register-CampaignReview.ps1',
    'pilot_adapter/candidate_screen.py','pilot_adapter/candidate_reviewer.py','pilot_adapter/campaign_progress.py'
}

function Assert-CampaignScreenApproval([string]$Campaign) {
    $path = Join-Path $Campaign 'candidate-screen-approval.json'
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
        throw 'The proposed review amendment has not been registered. No campaign was started.'
    }
    $record = Get-Content -Raw -LiteralPath $path | ConvertFrom-Json
    if ($record.policy -cne 'candidate-screen-v2' -or
        $record.campaign_sha256 -ine (Get-FileHash -LiteralPath "$Campaign\campaign-launch-identity.json").Hash) {
        throw 'Review-policy approval does not match the campaign.'
    }
    foreach ($file in Get-CampaignScreenFiles) {
        if ($record.files.$file -ine (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $file)).Hash) {
            throw "Review-policy approval does not match $file."
        }
    }
}

function Invoke-CampaignReviewScreen([string]$Campaign, [string]$Prompt, [string]$ReviewKey) {
    $request = Get-CampaignReviewRequest $Campaign $Prompt
    if (!$request) { return Microsoft.PowerShell.Utility\Read-Host -Prompt $Prompt }
    $candidate = $request.Candidate
    $parent = $request.Parent
    $model = Join-Path (Split-Path -Parent $candidate) 'transcript\model.json'
    $generation = Get-Content -Raw -LiteralPath $model | ConvertFrom-Json
    $python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
    $utils = 'C:\LOBPCG-Pilot\runtime-v2\venv\Lib\site-packages\torch\_linalg_utils.py'
    $json = & $python -B -m ai_lobpcg.pilot_adapter.candidate_screen $candidate $parent --utils $utils
    if ($LASTEXITCODE) { throw 'Candidate screen failed. No candidate was launched.' }
    $screen = $json | ConvertFrom-Json
    $successful = $null -ne $generation.outcome -and $generation.outcome -ceq 0
    $automatic = $successful -and $screen.disposition -ceq 'UNCHANGED' -and
        $screen.candidate_sha256 -ceq $screen.parent_sha256
    $reviewer = @{verdict = 'not_called'; usage = @{}}
    if ($successful -and $screen.disposition -ceq 'REVIEWER_ELIGIBLE') {
        Write-Host 'Deterministic check passed. Requesting isolated review (up to 60 seconds).'
        $reviewJson = $ReviewKey | & $python -B -m ai_lobpcg.pilot_adapter.candidate_reviewer $candidate $parent $utils
        if ($LASTEXITCODE) {
            $reviewer = @{verdict = 'unavailable'; reason = 'Reviewer process failed.'; usage = @{}}
        } else {
            $reviewer = $reviewJson | ConvertFrom-Json
        }
        $automatic = $reviewer.verdict -ceq 'agree' -and
            $reviewer.candidate_sha256 -ceq $screen.candidate_sha256 -and
            $reviewer.parent_sha256 -ceq $screen.parent_sha256
    }
    if ($automatic) {
        $decision = 'RUN'
    } else {
        Write-Host "Researcher review needed for pair $($request.Pair), round $($request.Slot), arm $($request.Arm)."
        $screen.reasons | ForEach-Object { Write-Host $_ }
        if ($reviewer.verdict -ne 'not_called') { Write-Host "Reviewer status $($reviewer.verdict). See the private review record after decision." }
        if (!$successful) {
            Write-Host 'The generation receipt did not report success.'
        }
        do {
            $decision = (Microsoft.PowerShell.Utility\Read-Host -Prompt $Prompt).Trim().ToUpperInvariant()
        } until ($decision -cin @('RUN','SKIP','EXIT'))
    }
    if ((Get-FileHash -LiteralPath $candidate).Hash -ine $screen.candidate_sha256 -or
        (Get-FileHash -LiteralPath $parent).Hash -ine $screen.parent_sha256) {
        throw 'Review inputs changed during screening or review. No candidate was launched.'
    }
    $audit = Join-Path (Split-Path -Parent $candidate) ("review-screen-" + [guid]::NewGuid() + ".json")
    [IO.File]::WriteAllText($audit, ([ordered]@{
        policy = 'candidate-screen-v2'
        approval_sha256 = (Get-FileHash -LiteralPath "$Campaign\candidate-screen-approval.json").Hash.ToLowerInvariant()
        reviewed_utc = [DateTime]::UtcNow.ToString('o')
        pair = $request.Pair
        arm = $request.Arm
        slot = $request.Slot
        screen = $screen
        reviewer = $reviewer
        decision = $decision
        automatic = $automatic
    } | ConvertTo-Json -Depth 5))
    if ($automatic) { Write-Host 'Recorded automatic RUN after candidate review.' }
    return $decision
}
