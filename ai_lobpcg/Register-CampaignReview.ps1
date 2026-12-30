[CmdletBinding()]
param([Parameter(Mandatory)][string]$Private,[Parameter(Mandatory)][string]$SealedHoldout,[switch]$Apply)
$ErrorActionPreference = 'Stop'
$Private = (Resolve-Path -LiteralPath $Private).Path
$privateRoot = (Resolve-Path -LiteralPath 'C:\LOBPCG-Pilot\private').Path
if ((Split-Path -Parent $Private) -ne $privateRoot) { throw 'Expected a registered private campaign.' }
if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -ne
    (Get-Content -Raw -LiteralPath 'C:\LOBPCG-Pilot\.lobpcg-pilot-researcher-sid').Trim()) {
    throw 'Only the registered researcher may register the amendment.'
}
. (Join-Path $PSScriptRoot 'Screen-CampaignReview.ps1')
$launch = Join-Path $Private 'campaign-launch-identity.json'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$lock = [IO.File]::Open((Join-Path $Private '.research-session.lock'), 'Open', 'Read', 'None')
Push-Location -LiteralPath $root
try {
    $check = @'
from pathlib import Path
import sys
from ai_lobpcg.broker import digest, read_json
from ai_lobpcg.pilot_adapter.main_controller import registration
from ai_lobpcg.pilot_adapter.main_registration import verify_round
from ai_lobpcg.pilot_adapter.candidate_screen import UTILS_SHA256

root, heldout = map(Path, sys.argv[1:])
baseline = root / "reproduction"
registration(root, baseline, heldout, "80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e")
linked = {"registration": root/"registration.json", "holdout": heldout/"seal.json",
          "baseline": baseline/"baseline.json"}
identity = read_json(root/"campaign-launch-identity.json")
if set(identity) != set(linked) | {"Invoke-MainCampaign.ps1", "Start-ResearchSession.ps1",
        "pilot_adapter/propose_main.py", "pilot_adapter/main_controller.py",
        "pilot_adapter/main_registration.py", "pilot_adapter/main_broker.py"}:
    raise ValueError("Unexpected launch identity fields")
for name, expected in identity.items():
    path = linked.get(name, Path("ai_lobpcg")/name)
    if digest(path).casefold() != expected.casefold():
        raise ValueError("Launch identity changed")
for slot in range(1, 9):
    if read_json(root/"pair-01"/f"release-{slot:03d}.json") != verify_round(root, "pair-01", slot):
        raise ValueError("Released feedback changed")
for arm in ("A", "B"):
    directory = root/"pair-01"/arm
    if (not (directory/"intent-009.json").is_file()
            or (directory/"evaluation-intent-009").exists() or (directory/"proposal-009").exists()):
        raise ValueError("Round 9 activation boundary differs")
if digest(Path(r"C:\LOBPCG-Pilot\runtime-v2\venv\Lib\site-packages\torch\_linalg_utils.py")) != UTILS_SHA256:
    raise ValueError("Protected quadratic-form utility changed")
'@
    $check | & $python -B - $Private $SealedHoldout
    if ($LASTEXITCODE) { throw 'Registration preflight failed.' }
    $files = [ordered]@{}
    foreach ($file in Get-CampaignScreenFiles) {
        $files[$file] = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $file)).Hash
    }
    $record = [ordered]@{
        policy = 'candidate-screen-v2'
        campaign_sha256 = (Get-FileHash -LiteralPath $launch).Hash
        boundary = @{pair='pair-01'; first_round=9; closed_slots=16; arms=@('A','B')}
        registered_utc = [DateTime]::UtcNow.ToString('o')
        files = $files
    }
    $json = $record | ConvertTo-Json -Depth 5
    if (!$Apply) { $json; return }
    $target = Join-Path $Private 'candidate-screen-approval.json'
    $stream = [IO.File]::Open($target, 'CreateNew', 'Write', 'None')
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($json)
        $stream.Write($bytes,0,$bytes.Length)
    } finally { $stream.Dispose() }
    Assert-CampaignScreenApproval $Private
    Write-Host "Registered candidate-screen-v2 at $target"
} finally {
    Pop-Location
    $lock.Dispose()
}
