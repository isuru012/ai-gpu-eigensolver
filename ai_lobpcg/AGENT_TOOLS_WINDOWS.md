# Minimal tools for the two proposal accounts

Both agents reported offline discovery failures. The researcher checked their standard per-user Python and Codex paths, npm wrapper locations and WindowsApps executable aliases, and found none there. Cross-user Appx enumeration was unavailable. Run Discover under each account to check its effective PATH and current-user package registration. No tool from the researcher or worker profile should be shared. The proposal adapter uses only the Python standard library and launches codex.exe as a subprocess.

The proposed pair is the same minimal x64 Python 3.10.6, using the verified installer already staged by the researcher, and the same official standalone Codex 0.172.0 release. The researcher's desktop alpha is a separate installation. The full standalone package includes the Windows helpers and avoids Node/npm. OpenAI also supports the official standalone installer and npm, but using a release archive pins one artifact and its SHA-256 for both accounts. [Official installation options](https://github.com/openai/codex#quickstart) · [Pinned bundle and digest](https://github.com/openai/codex/releases/expanded_assets/rust-v0.172.0) · [Python release](https://www.python.org/downloads/release/python-3106/).

## Preview and discover

From the researcher checkout:

    .\ai_lobpcg\Setup-AgentToolsWindows.ps1 -Stage Plan

After staging just the script in each account's existing workspace, open a separate local Windows shell in each identity. For example:

    runas /user:"$env:COMPUTERNAME\LobAgentA" "powershell.exe -NoProfile"
    runas /user:"$env:COMPUTERNAME\LobAgentB" "powershell.exe -NoProfile"

In each new window:

    $Account = $env:USERNAME
    Set-Location (Join-Path 'C:\LOBPCG-Pilot' $Account)
    .\Setup-AgentToolsWindows.ps1 -Stage Discover -Account $Account

## Only after approval to install

In the researcher checkout, fetch the official archive once and verify it before handing it to either account. Use an existing verified Python installer copy from the researcher staging area. Never copy a Python environment or an authentication folder.

    $PythonInstaller = 'artifacts/stage4-research-before-20261129-001644/python-3.10.6-amd64.exe'
    $CodexArchive = 'artifacts/codex-package-x86_64-pc-windows-msvc-0.172.0.tar.gz'
    if ((Get-FileHash -LiteralPath $PythonInstaller).Hash -ine '678c4d8fb90771baaa5c710b0e9608bc13423e66bd618a8521f8f431dabdf4d7') { throw 'Python installer hash differs' }
    if (!(Test-Path -LiteralPath $CodexArchive)) {
        curl.exe --fail --silent --show-error --location --proto '=https' --proto-redir '=https' --output "$CodexArchive.partial" 'https://github.com/openai/codex/releases/download/rust-v0.172.0/codex-package-x86_64-pc-windows-msvc.tar.gz'
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$CodexArchive.partial").Hash -ine 'b723674d7caf26a3f55121a02d6cad8f3ac8ddf5860747a6edde1c904cf593af') { throw 'Official archive download or digest check failed' }
        Move-Item -LiteralPath "$CodexArchive.partial" -Destination $CodexArchive
    }
    if ((Get-FileHash -LiteralPath $CodexArchive).Hash -ine 'b723674d7caf26a3f55121a02d6cad8f3ac8ddf5860747a6edde1c904cf593af') { throw 'Codex bundle hash differs' }
    foreach ($Account in 'LobAgentA','LobAgentB') {
        $Root = Join-Path 'C:\LOBPCG-Pilot' $Account
        Copy-Item -LiteralPath '.\ai_lobpcg\Setup-AgentToolsWindows.ps1',$PythonInstaller,$CodexArchive -Destination $Root
    }

In each separate, non-elevated agent window:

    $Account = $env:USERNAME
    Set-Location (Join-Path 'C:\LOBPCG-Pilot' $Account)
    .\Setup-AgentToolsWindows.ps1 -Stage Install -Account $Account -InstallerPath .\python-3.10.6-amd64.exe -CodexArchive .\codex-package-x86_64-pc-windows-msvc-0.172.0.tar.gz -Record

Install fails if targets already exist. Inspect partial results before any retry. Verify is repeatable, sets PATH only for the current PowerShell process, and points CODEX_HOME to a private directory inside that account's own workspace. Neither command authenticates. No venv or third-party Python packages are needed because the adapter only imports the standard library. No machine-wide installation or ACL change is planned.

## Verification after both installations

From the researcher account confirm the four executable paths exist, then compare both receipts' Python and Codex executable hashes, versions and helper hashes. Keep receipts local until reviewed. In each agent window:

    $Account = $env:USERNAME
    $Peer = if ($Account -eq 'LobAgentA') { 'LobAgentB' } else { 'LobAgentA' }
    $Own = Join-Path 'C:\LOBPCG-Pilot' $Account
    $Other = Join-Path 'C:\LOBPCG-Pilot' $Peer
    Set-Location $Own
    .\Setup-AgentToolsWindows.ps1 -Stage Verify -Account $Account -Record
    .\Test-PostInstallWindows.ps1 -Account $Account
    .\Test-AgentIsolation.ps1 -ExpectedAccount "$env:COMPUTERNAME\$Account" -WritableRoot $Own -ForbiddenFiles @("$Other\python3106\python.exe","$Other\codex-0.172.0\bin\codex.exe")

The existing post-install probe includes worker executables and solver code. The extra probe checks reciprocal peer tool access. From LobWorker rerun only its own existing Test-PostInstallWindows.ps1 under LobWorker to confirm isolation and package pins. Do not accept missing peer paths as evidence of denial. If Codex reports that it cannot start its sandbox under the standard account, stop and investigate the supported configuration. Do not use full-access mode.

## Subsequent Codex login and smoke, after separate approval

In each agent account's own PowerShell, rerun Verify to activate the account-local PATH and CODEX_HOME. Then:

    codex login status
    # If sign-in is needed and approved, run interactively without a transcript.
    codex login
    codex login status
    # Only after explicit inference approval:
    $Model = Read-Host 'Same registered Codex model ID in both accounts'
    codex exec --ephemeral --skip-git-repo-check --sandbox read-only --model $Model 'Reply with PONG only. Do not use tools or read files.'

Do not transfer authentication files, tokens or shell history. The expected smoke response is PONG with a successful exit. Installation, live account verification, sign-in, and inference are pending.

### Researcher-side receipt checks

After both account windows finish installation, confirm the four local executable files exist before crediting the reciprocal denial probes:

    foreach ($Name in 'LobAgentA','LobAgentB') {
        $Root = "C:\LOBPCG-Pilot\$Name"
        Get-Item -LiteralPath "$Root\python3106\python.exe","$Root\codex-0.172.0\bin\codex.exe"
    }

Then, in **each existing agent window**, run the repeatable verification entry point:

    & "C:\LOBPCG-Pilot\$env:USERNAME\Run-AgentToolsOffline.ps1" -VerifyOnly

This verifies the pinned binaries, checks each proposal-adapter CLI flag, runs the standard isolation probe, and checks peer executable denial. Report the resulting agent-tools and offline-check receipt paths. These files contain tool metadata and probe outcomes, not sign-in material.

## Worker runtime integrity before candidate execution

The worker account currently inherits Modify on both Python trees, including the base interpreter, virtual-environment interpreter, and installed torch solver source. The alternate-account launcher protects the researcher and agent workspaces but cannot prevent candidate code running as LobWorker from persisting changes to those worker-owned files. The import verifier checks exact versions and one upstream source file; it is not a full runtime integrity or recovery mechanism.

Keep GPU candidate execution blocked until runtime integrity is addressed. Proposed next change for approval: create a researcher-owned runtime outside the worker-writable workspace and make both the Python base and its dedicated venv readable and executable, but not writable or replaceable, by LobWorker. Keep both agent SIDs denied. Recreate or rebase the venv explicitly for the protected base and verify both prefixes and imports. Record hashes for the entire protected runtime. Before the first candidate, test file and directory writes, rename/delete, and ACL changes as non-elevated LobWorker. Verify that a CPU worker invocation still works from a separate temporary job directory and compare the runtime manifest before and after. Recheck scope before considering GPU candidates. This would protect the runtime files; it would not by itself make arbitrary candidate code safe or isolate all worker profile state.

Do not treat the existing writable trees or the installation receipts as proof of runtime immutability. No ACL changes or restoration have been performed.
