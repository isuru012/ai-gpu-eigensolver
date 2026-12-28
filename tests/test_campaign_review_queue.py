import json
from pathlib import Path
import shutil
import subprocess

import pytest


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
REPO = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell unavailable")
@pytest.mark.parametrize("scenario", ["RUN", "SKIP", "missing", "candidate", "parent"])
def test_nested_campaign_review_prompt(tmp_path, scenario):
    campaign = tmp_path / "test-campaign"
    candidate = campaign / "pair-01" / "A" / "intake-009" / "solver.py"
    candidate.parent.mkdir(parents=True)
    candidate.write_text("candidate\n")
    parent = campaign / "solver.py"
    parent.write_text("parent\n")
    # Match the launcher calling a child script which dot-sources the controller.
    controller = tmp_path / "controller.ps1"
    controller.write_text(
        'function Invoke-Controller { Read-Host "Review private candidate '
        '$candidate against $parent. Enter RUN, SKIP or EXIT" }\n'
    )
    child = tmp_path / "child.ps1"
    child.write_text(". $controller\nInvoke-Controller\n")
    script = tmp_path / "check.ps1"
    script.write_text(
        r"""
param($repo,$campaign,$candidate,$parent,$scenario,$controller,$child)
$ErrorActionPreference = 'Stop'
. (Join-Path $repo 'ai_lobpcg\CampaignReviewQueue.ps1')
function Read-Host([string]$Prompt) { Wait-CampaignReview $campaign $Prompt }
function Start-Sleep { throw 'waiting without a review' }
$receipt = Get-CampaignReviewPath $campaign 1 A 9
if ($scenario -ne 'missing') {
    $record = @{
        schema = 1
        decision = if ($scenario -eq 'SKIP') {'SKIP'} else {'RUN'}
        candidate_sha256 = (Get-FileHash $candidate).Hash
        parent_sha256 = (Get-FileHash $parent).Hash
    }
    if ($scenario -eq 'candidate') { $record.candidate_sha256 = 'stale' }
    if ($scenario -eq 'parent') { $record.parent_sha256 = 'stale' }
    [IO.File]::WriteAllText($receipt, ($record | ConvertTo-Json))
}
try { @{decision = (& $child)} | ConvertTo-Json -Compress }
catch { @{error = $_.Exception.Message} | ConvertTo-Json -Compress }
"""
    )
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
         str(REPO), str(campaign), str(candidate), str(parent), scenario,
         str(controller), str(child)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    if scenario in {"RUN", "SKIP"}:
        assert report == {"decision": scenario}
    elif scenario == "missing":
        assert report == {"error": "waiting without a review"}
    else:
        assert "does not match" in report["error"]
