# Stage 4: separate worker tools

Provision with the standard LobWorker account only. The dedicated base and venv go under C:\LOBPCG-Pilot\LobWorker, whose DACL explicitly denies both agent SIDs. No PATH update, machine installation, research environment access, or ACL change is required for this plan. The existing research interpreter, archives and protocol stay private. The worker itself owns its environment. Reverify the imports before pilot work and continue reviewing candidate code.

The worker package list is the researcher environment's read-only pip freeze --all inventory. PyTorch is downloaded separately from its official CUDA 12.6 index; all other wheels come from PyPI. Download wheel artifacts without dependency expansion, record their hashes, install from that wheelhouse without network access, then check dependency consistency and exact package pins. The Python installer must match the release digest and have valid Python Software Foundation Authenticode. The installed solver file must match the pinned byte hash. No stage in this script invokes CUDA availability or runs a workload. See [official Python release](https://www.python.org/downloads/release/python-3106/) and [PyTorch wheel index](https://download.pytorch.org/whl/cu126/torch/).

## Preview now

    .\ai_lobpcg\Setup-WorkerWindows.ps1 -Stage Plan

## Only after installation approval

In the researcher shell, copy the three named bootstrap files into the dedicated worker workspace after reviewing them. Do not copy the research venv or any private evidence.

    $Worker = 'C:\LOBPCG-Pilot\LobWorker'
    Copy-Item -LiteralPath '.\ai_lobpcg\Setup-WorkerWindows.ps1','.\ai_lobpcg\worker-pypi-requirements.txt','.\ai_lobpcg\verify_worker.py' -Destination $Worker
    runas /user:"$env:COMPUTERNAME\LobWorker" "powershell.exe -NoProfile"

In the resulting, non-elevated LobWorker window:

    Set-Location 'C:\LOBPCG-Pilot\LobWorker'
    .\Setup-WorkerWindows.ps1 -Stage Plan
    .\Setup-WorkerWindows.ps1 -Stage Install
    .\Setup-WorkerWindows.ps1 -Stage Verify

A partial installation is retained for review. Install refuses existing targets; Verify is repeatable. Inspect the installer.json, wheel-manifest.json and verified-worker.json in the install directory. The intended launcher path below is only confirmed once Verify succeeds.

    $WorkerPython = 'C:\LOBPCG-Pilot\LobWorker\worker-venv\Scripts\python.exe'

## Per-account executable and isolation checks

Open LobAgentA and LobAgentB Windows PowerShell windows separately using runas as in PILOT_WINDOWS.md. In each, from its own workspace, run the following with an accessible Python 3.10 or newer and a locally accessible Codex binary. These commands make no authenticated request.

    Get-Command python,codex -ErrorAction Stop | Select-Object Name,Source
    python -I -c 'import sys, subprocess, json; print(sys.executable, sys.version)'
    python .\propose.py --help
    codex --version
    codex exec --help

A researcher-profile Python path, an inaccessible WindowsApps entry, or a Start-Process error does not qualify. If tools are unavailable, stop and seek separate approval for a local agent installation. Never copy Codex auth data or grant access to researcher profile directories. The worker does not need Codex.

Repeat the forbidden read/write test from PILOT_WINDOWS.md under all three restricted identities. From each agent account, additionally add these existing worker files to the forbidden array before invoking Test-AgentIsolation.ps1:

    $Forbidden += @(
        'C:\LOBPCG-Pilot\LobWorker\worker-venv\Scripts\python.exe',
        'C:\LOBPCG-Pilot\LobWorker\worker-venv\Lib\site-packages\torch\_lobpcg.py'
    )

Confirm the paths really exist from the researcher account before probing, because a missing path also cannot be opened. The worker should be able to run its own verified interpreter and must still fail read and write probes against private and peer targets. Keep the probes, offline version output and manifest paths for the next checkpoint. Stop before sign-in, inference or GPU reproduction.

## Post-install checkpoint

The worker install is complete. The researcher ran corrected verification successfully as non-elevated LobWorker. [Compact installation history and wheel hashes](worker-environment-provenance.json) preserve this result and the earlier failures. The corrected verifier compares distribution metadata and exact versions. It accepts the naming representation of a direct-wheel install without ignoring version differences.

The researcher prechecked that the forbidden files exist and staged Test-PostInstallWindows.ps1 in all three workspaces. In a researcher PowerShell, open the three Windows identities separately:

    runas /user:"$env:COMPUTERNAME\LobAgentA" "powershell.exe -NoProfile"
    runas /user:"$env:COMPUTERNAME\LobAgentB" "powershell.exe -NoProfile"
    runas /user:"$env:COMPUTERNAME\LobWorker" "powershell.exe -NoProfile"

Run exactly one corresponding command in each new window:

    & 'C:\LOBPCG-Pilot\LobAgentA\Test-PostInstallWindows.ps1' -Account LobAgentA
    & 'C:\LOBPCG-Pilot\LobAgentB\Test-PostInstallWindows.ps1' -Account LobAgentB
    & 'C:\LOBPCG-Pilot\LobWorker\Test-PostInstallWindows.ps1' -Account LobWorker

Both agents must fail open-for-read and open-for-write probes on the installed worker interpreter and torch solver. They must also pass tool execution, since discovery on PATH alone is inconclusive. The worker checks its private, checkout and peer boundaries and reruns the CPU-only environment verifier. Proceed only when all three probes pass. If one tool fails, record the account, executable path if resolved, and the first non-secret error. That determines whether additional software actually needs approval.

## Later authentication and inference

The following commands are prepared for each agent independently. Wait for approval before starting inference. Enter credentials in the account window and do not log the authentication interaction.

    Set-Location (Join-Path 'C:\LOBPCG-Pilot' $env:USERNAME)
    codex login status
    # Only if sign-in is needed and you choose to proceed:
    codex login
    codex login status
    # Only after explicit inference approval:
    $Model = Read-Host 'Registered Codex model ID (same for both arms)'
    codex exec --ephemeral --skip-git-repo-check --sandbox read-only --model $Model 'Reply with PONG only. Do not use tools or read files.'

A successful smoke returns PONG and exits normally. Keep credentials, tokens and auth files outside experimental outputs. A tool availability test is not an authenticated session test.
