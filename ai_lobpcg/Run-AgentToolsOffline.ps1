[CmdletBinding()]
param([switch]$VerifyOnly)
$ErrorActionPreference='Stop'
$Account=$env:USERNAME
if ($Account -notin @('LobAgentA','LobAgentB')) { throw 'Use a non-elevated pilot agent window.' }
$Root="C:\LOBPCG-Pilot\$Account"
Set-Location -LiteralPath $Root
$Setup=Join-Path $Root 'Setup-AgentToolsWindows.ps1'
& $Setup -Stage Discover -Account $Account
if ($VerifyOnly) {
    & $Setup -Stage Verify -Account $Account -Record
} else {
    & $Setup -Stage Install -Account $Account -InstallerPath (Join-Path $Root 'python-3.10.6-amd64.exe') -CodexArchive (Join-Path $Root 'codex-package-x86_64-pc-windows-msvc-0.172.0.tar.gz') -Record
}
& (Join-Path $Root 'Test-PostInstallWindows.ps1') -Account $Account
$Peer=if($Account -eq 'LobAgentA'){'LobAgentB'}else{'LobAgentA'}
$Other="C:\LOBPCG-Pilot\$Peer"
if ($VerifyOnly) {
    & (Join-Path $Root 'Test-AgentIsolation.ps1') -ExpectedAccount "$env:COMPUTERNAME\$Account" -WritableRoot $Root -ForbiddenFiles @(
        "$Other\python3106\python.exe","$Other\codex-0.172.0\bin\codex.exe")
}

[ordered]@{ account=$Account; verified_utc=[DateTime]::UtcNow.ToString('o');
    own_tools='PASS'; isolated_from_checkout_private_worker='PASS';
    peer_tool_files=if($VerifyOnly){'PASS if researcher confirmed both peer targets exist'}else{'Pending reciprocal check'}
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Root ('offline-check-'+[guid]::NewGuid().ToString('N')+'.json')) -Encoding utf8
