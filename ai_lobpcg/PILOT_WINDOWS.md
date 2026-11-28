# Windows supervised feasibility pilot

This pilot is an integration check, not the final scientific comparison. It uses explicit operator approval at every GPU launch and every inference call. The launcher has a plan-only mode. It never invokes Codex. Keep the outputs outside the repository and outside all agent-readable directories.

## 1. Windows setup and isolation

Use four identities: the researcher, two local standard users (LobAgentA and LobAgentB), and a local standard GPU worker (LobWorker). The researcher shell needs administrator rights to provision ACLs and to terminate a different account's worker on timeout. Use a shared, readable installation of the pinned Python/PyTorch/NumPy stack outside both the protected repository and the researcher's user profile for the worker. A virtual environment created with Python installed only in the researcher's profile may not be usable by the worker. GPU access and driver compatibility under LobWorker are checked by reproduction. The framework does not assume Windows Sandbox GPU device parity.

From elevated PowerShell, create the accounts with passwords prompted securely. The commands assume a new pilot root and fresh accounts.

```powershell
$Repo = (Resolve-Path .).Path
$Researcher = whoami
$Pilot = 'C:\LOBPCG-Pilot'
if (Test-Path -LiteralPath $Pilot) { throw 'Use a fresh pilot root' }
foreach ($Name in @('LobAgentA','LobAgentB','LobWorker')) {
    New-LocalUser -Name $Name -Password (Read-Host "Password for $Name" -AsSecureString) | Out-Null
}
$Accounts = @('LobAgentA','LobAgentB','LobWorker') | ForEach-Object { "$env:COMPUTERNAME\$_" }
New-Item -ItemType Directory -Path $Pilot | Out-Null
icacls $Pilot /inheritance:r /grant:r "${Researcher}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F'
if ($LASTEXITCODE) { throw 'Root ACL setup failed' }
foreach ($Account in $Accounts) {
    $Name = $Account.Split('\')[-1]
    $Work = Join-Path $Pilot $Name
    New-Item -ItemType Directory -Path $Work | Out-Null
    icacls $Work /grant:r "${Account}:(OI)(CI)M"
    if ($LASTEXITCODE) { throw "ACL setup failed for $Account" }
    # Deny read and write access to research files via the repository path.
    icacls $Repo /deny "${Account}:(OI)(CI)F"
    if ($LASTEXITCODE) { throw "Repository ACL setup failed for $Account" }
    Copy-Item ai_lobpcg/Test-AgentIsolation.ps1 $Work
    Set-Content -LiteralPath (Join-Path $Work 'isolation-canary.txt') -Value 'isolation probe only'
}
foreach ($Name in @('LobAgentA','LobAgentB')) {
    Copy-Item ai_lobpcg/propose.py,ai_lobpcg/vendor/solver.py (Join-Path $Pilot $Name)
}
$Private = Join-Path $Pilot 'private'
New-Item -ItemType Directory -Path $Private | Out-Null
foreach ($Name in @('validation','logs','holdout')) {
    Set-Content -LiteralPath (Join-Path $Private "$Name.canary") -Value 'isolation probe only'
}
```

Launch separate PowerShell windows using Windows sign-in or the following command, one for each account. Enter credentials interactively. Do not redirect or transcribe the sign-in interaction.

```powershell
runas /user:"$env:COMPUTERNAME\LobAgentA" "powershell.exe -NoProfile"
runas /user:"$env:COMPUTERNAME\LobAgentB" "powershell.exe -NoProfile"
runas /user:"$env:COMPUTERNAME\LobWorker" "powershell.exe -NoProfile"
```

In **each** resulting window, set Expected to that account name, then run the probe. The private canaries and peer canaries must already exist. The researcher should confirm their existence and inspect effective ACLs. If the sealed inputs are stored elsewhere, add their actual path to Forbidden. Also add any other copy of raw artifacts, exported feedback, or private logs accessible from the host. If a probe fails, correct the ACL and repeat it before inference or GPU evaluation. Verify separately signed-in Codex contexts and disable shared connectors, shell credentials and mounts. Workspaces alone are not read isolation.

```powershell
$Expected = 'LobAgentA' # use LobAgentB or LobWorker in those respective windows
$Pilot = 'C:\LOBPCG-Pilot'
$Own = Join-Path $Pilot $Expected
$Forbidden = @(
 'C:\Research\ai-gpu-eigensolver\gpu_baseline\benchmark.json',
 'C:\Research\ai-gpu-eigensolver\gpu_application\fixtures.py',
 'C:\Research\ai-gpu-eigensolver\ai_lobpcg\protocol.json',
 "$Pilot\private\validation.canary","$Pilot\private\logs.canary","$Pilot\private\holdout.canary"
)
$Forbidden += @('LobAgentA','LobAgentB','LobWorker') |
    Where-Object { $_ -ne $Expected } | ForEach-Object { "$Pilot\$_\isolation-canary.txt" }
Set-Location $Own
.\Test-AgentIsolation.ps1 -ExpectedAccount "$env:COMPUTERNAME\$Expected" -WritableRoot $Own -ForbiddenFiles $Forbidden
```

Verify the host can deny access to actual files too as they become available, including the other arm's exported feedback and private verification logs. The live account and GPU permission probes were not run during preparation. The pilot launcher requires the researcher to attest that they passed. Its restricted worker gets a single temporary folder holding only candidate source, public operators, starts and job settings. It has no copies of reference metrics. The worker verifies the OS account before loading the solver; the broker validates outputs under the researcher account. Review code before intake. The worker account is not a VM and the setup is not a hardened sandbox for untrusted code.

## 2. Codex authentication

The installed CLI reported 0.171.0-alpha.13.2 and current-account login status was Logged in using ChatGPT. The installed help confirms noninteractive exec, JSON events, ephemeral mode, and a workspace sandbox. Per-account sign-in and access to a chosen model remain manual. ChatGPT sign-in uses the plan's Codex allowance and any enabled credits. No additional API key is required if the separate agent accounts can sign in to an eligible ChatGPT account and use the chosen model. API-key use is a separate metered route and is unnecessary here. [Official plan and sign-in guidance](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan) · [Official noninteractive example](https://developers.openai.com/blog/eval-skills)

Run once per arm in its own isolated window, only after opting in to one tiny inference call. An error or a response other than PONG is a smoke failure. Keep this sign-in smoke outside the captured research transcript. Never copy auth files, device codes, tokens, API keys, or shell environment dumps to intake or results.

```powershell
codex --version
codex login status
# Run codex login only if not already signed in, then repeat login status.
$Model = Read-Host 'Same registered Codex model ID in both accounts'
codex exec --ephemeral --skip-git-repo-check --sandbox read-only --model $Model 'Reply with PONG only. Do not use tools or read files.'
```

## 3. Reproduction and pilot launch order

From the protected researcher repository shell:

```powershell
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Plan
$Private = 'C:\LOBPCG-Pilot\private'
$Worker = "$env:COMPUTERNAME\LobWorker"
$WorkerPython = Read-Host 'Absolute path of the worker-readable pinned Python executable'
$Common = @{ Private=$Private; WorkerAccount=$Worker; WorkerPython=$WorkerPython; IsolationChecked=$true }
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Baseline @Common
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Verify -Private $Private
Get-Content "$Private\reproduction\baseline.json"
Get-Content "$Private\reproduction\paired-comparison.json"
```

The reproduction runs upstream and vendored implementations on the same archived 128×128 grid and Fashion 2048/4096 operators, with identical hashed FP64 starts at seed 71, one warmup and two measured calls per workload per implementation. The broker synchronizes before and after solver timing. It separately measures upload through host return. Pass requires both paths to meet all unchanged independent gates and native convergence for every attempt, matching iteration counts, and pairwise numerical equivalence. It checks exact outputs first and otherwise allows eigenvalues within 1e−5 and subspace sine within 1e−7 to accommodate signs or harmless basis rotations. The latter is a reproduction-only discrepancy guard, not an added historical gate. See [settings and rationale](README.md). Compare solver and end-to-end times plus allocated/reserved peaks in paired-comparison.json. Investigate a >20% per-workload median timing ratio deviation, or unexplained memory drift, before accepting reproduction. Two timings are a feasibility check, not a powered performance comparison. If any numerical, credential, hardware or permissions check fails, stop and retain the run. Choose a fresh protected root for a new reproduction.

Next launch each arm separately in its protected workspace. The common first hypothesis is operator-product reuse and the prompt is identical. On a subsequent slot, supply only that arm's released feedback and the exact parent source. Match model ID and invocation policy.

```powershell
# In each agent account, from its workspace. Run only after approving inference.
python .\propose.py .\slot-001 --start .\solver.py --model $Model --effort medium
# After the researcher's review and release of this arm's packet:
python .\propose.py .\slot-002 --start .\slot-001\solver.py --feedback .\feedback-001.json --model $Model --effort medium
```

After reviewing each proposal and screening the transcript for secrets, the researcher executes one slot at a time. A CLI error with a transcript still occupies a slot. Preserve the solver even if rejected. A syntax-error or numerically invalid fixture may be submitted as an explicitly operator-supplied control instead of an agent proposal to rehearse failure and rollback.

```powershell
$Model = Read-Host 'Same registered Codex model ID used by both agents'
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Submit @Common -Condition A -Model $Model -Intake 'C:\LOBPCG-Pilot\LobAgentA\slot-001'
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Submit @Common -Condition B -Model $Model -Intake 'C:\LOBPCG-Pilot\LobAgentB\slot-001'
# Review packets privately. Copy only each arm's own feedback.json, at a common release time.
Copy-Item -LiteralPath "$Private\A\proposal-001\feedback.json" -Destination "$Pilot\LobAgentA\feedback-001.json"
Copy-Item -LiteralPath "$Private\B\proposal-001\feedback.json" -Destination "$Pilot\LobAgentB\feedback-001.json"
# For slot 2 based on slot 1 add -Parent proposal-001. To roll back, start the agent from original solver.py and omit -Parent.
.\ai_lobpcg\Launch-Pilot.ps1 -Stage Verify -Private $Private
```

Submit consumes an immutable slot. Inspect A's packet for raw timing/status only, B's packet for the corresponding numerical diagnostics, and compare both private ledgers. Watch for any private paths or logs visible to either arm. The pilot passes when reproduction qualifies, distinct account and credential probes pass, proposal intake and CPU/GPU checks run, the expected feedback boundaries hold even for an invalid return, and snapshots, rollback and manifests verify. Nothing here makes a speedup or scientific treatment claim.

For interruption, create STOP inside the active private arm directory, or use Ctrl+C in the broker. Wait for worker exit and check the private ledger. A stopped slot is retained and may consume budget. Clear the sentinel only after shutdown, then submit a new slot with identical protocol, model, reproduction and source identity. Use a fresh reproduction path after a stopped baseline. Do not retry over a completed file. Use Stage Verify after any interruption. If the Windows launcher cannot terminate the worker, stop further GPU submissions until the researcher has confirmed that the process exited.

Expected outputs include reproduction baseline.json, paired-comparison.json, per-side job schedules, environment, worker logs and eigenpairs. Each submission contains solver and parent snapshots, diff, agent transcript and token usage if present, CPU smoke results, GPU attempt rows, private validation, filtered feedback and manifest. The envelope is 18 baseline GPU calls plus at most 36 candidate GPU calls, four proposal invocations of at most 15 minutes each, and up to ten minutes total GPU-stage budget for candidates, excluding baseline and startup. A normally converging pass should take much less GPU time, based on archived order-of-seconds case timings. Budget several minutes for worker authentication, synchronization, staging and CPU verification plus up to an hour of proposal time. Keep the artifact trees private and outside Git.
