# Worker runtime protection plan

GPU candidate execution stays on hold. LobWorker currently owns and can modify its Python installation and virtual environment. An untrusted solver could change a file that another invocation later imports. The existing CPU verifier validates the package metadata and one solver hash but cannot exclude persistent edits elsewhere.

## Preferred deployment

1. From the researcher identity, stage a dedicated runtime under a new researcher-owned sibling of the three account workspaces. Retain the original verified worker install and its provenance. Copy only the Python base and venv, and audit for reparse points before copying. Use a new tree with a fixed absolute base path. Rebase pyvenv.cfg inside the copy to that base and verify that the relocated Windows venv launcher actually resolves it. If relocation fails, construct the protected tree at its final location from the approved installer and saved wheels.
2. Protect the runtime root and descendants with a researcher-controlled owner and ACL. Give LobWorker read and execute on the runtime and no permission to write, replace or delete files, rename the runtime root, or edit its DACL. Protection must hold for parent directories and inherited rules too. Keep both agent identities denied. Review inherited and explicit ACLs after copying, since copying a data tree and copying its security descriptors are distinct operations.
3. Keep the per-invocation job directory writable and outside the runtime. Keep the broker and all references private. Launch the interpreter by absolute path with isolated Python mode and bytecode writing disabled. Verify imported modules originate in the approved runtime, and pin the DLL/executable search paths. Check for writable import locations, Python startup hooks, and user profile state outside the runtime. Freeze the command line, environment recipe and runtime hashes in the run identity.
4. Verify under non-elevated LobWorker using harmless canaries. It must be able to read/execute the interpreter and import pinned packages. It must fail attempts to change a canary file, create a sibling file, rename or delete a sacrificial directory, and change a sacrificial ACL inside the protected tree. Both agents must fail read/write probes. The researcher must retain full control and be able to verify the saved wheel and runtime hashes.
5. Run an operator-controlled CPU subprocess against the protected interpreter under the actual worker account. Require exact package pins, solver hash, unchanged code and environment manifest before and after, and successful job-directory-only output. Do not promote a GPU candidate solely on this result. Review child process cleanup, remaining profile state and other writable execution surfaces first.

This plan targets persistence in runtime files. It does not establish a sandbox against arbitrary code. Stronger process and profile isolation is needed for unattended unreviewed candidate evaluation. For a supervisor-approved pilot, keep manual source review and the private broker. Do not treat an inventory check as restoration: restoration would require a trusted pristine copy, complete content verification after recreating the runtime and terminating all worker processes before every reset.

No runtime files, ACLs or launcher settings were changed for this plan.

## Implementation ready for review

Setup-ProtectedRuntime.ps1 defaults to Plan. Apply creates only C:\LOBPCG-Pilot\runtime-v1. It refuses an existing target and checks the pilot parent owner and allow entries first. The copy operation carries data and attributes, without copying source ACLs or ownership. It assigns the new tree to the researcher, grants only read and execute to LobWorker, and explicitly denies both agents. The source Python, venv, researcher checkout, and Stage 2 ACL snapshot stay in place. The current C: volume meets the script's 8 GiB staging requirement.

The harness now runs by absolute path from the sealed runtime, rather than from the writable worker job. The launcher requires a manifest digest from the researcher. A content audit detects changed, missing and additional files, including new import hooks under the runtime, before and after each restricted child. The broker independently checks its validator sources around each invocation. Job inputs, outputs, caches and temporary directories are private to a fresh job; bytecode writes are disabled and PATH is constrained. Hashing is outside the measured solve and can add staging time. No independent thresholds, iteration caps, seeds or budgets change.

### Exact commands after approval

From the researcher checkout, preview is safe now:

    .\ai_lobpcg\Setup-ProtectedRuntime.ps1 -Stage Plan

Only after approval, in elevated Windows PowerShell as the researcher:

    .\ai_lobpcg\Setup-ProtectedRuntime.ps1 -Stage Apply
    if (!$?) { throw 'Stop after protected runtime setup failure' }
    $Runtime = 'C:\LOBPCG-Pilot\runtime-v1'
    $RuntimePin = (Get-FileHash -LiteralPath "$Runtime\fingerprint.json").Hash
    $RuntimePin
    icacls.exe $Runtime
    Copy-Item -LiteralPath '.\ai_lobpcg\Test-ProtectedRuntime.ps1' -Destination 'C:\LOBPCG-Pilot\LobWorker'

Capture the printed manifest digest on the researcher side. Do not substitute a digest from a worker-generated receipt. The staging script writes only the new tree's ACLs and rejects unexpected access on the pilot parent. Original Stage 2 ACL rollback data remains in C:\LOBPCG-Pilot\repository-acl-before.json.

Run in the actual non-elevated LobWorker account:

    & 'C:\LOBPCG-Pilot\LobWorker\Test-ProtectedRuntime.ps1'

Require successful CPU imports and denied modification, creation, deletion, replacement, rename and DACL/owner rights. The probe requests directory rights without attempting to delete or rename actual runtime directories. Destructive operations target sacrificial canaries only. Any successful forbidden operation invalidates this deployment. Then, from each agent's own PowerShell, require read/write denial against prechecked existing targets:

    $Own = Join-Path 'C:\LOBPCG-Pilot' $env:USERNAME
    & "$Own\Test-AgentIsolation.ps1" -ExpectedAccount "$env:COMPUTERNAME\$env:USERNAME" -WritableRoot $Own -ForbiddenFiles @(
        'C:\LOBPCG-Pilot\runtime-v1\venv\Scripts\python.exe',
        'C:\LOBPCG-Pilot\runtime-v1\venv\Lib\site-packages\torch\_lobpcg.py',
        'C:\LOBPCG-Pilot\runtime-v1\harness\worker.py'
    )

After all live probes, return to the elevated researcher checkout for the CPU test only:

    $Common = @{
        Private = 'C:\LOBPCG-Pilot\private'
        WorkerAccount = "$env:COMPUTERNAME\LobWorker"
        WorkerPython = 'C:\LOBPCG-Pilot\runtime-v1\venv\Scripts\python.exe'
        RuntimeSha256 = $RuntimePin
        IsolationChecked = $true
    }
    .\ai_lobpcg\Launch-Pilot.ps1 -Stage CpuCheck @Common
    .\ai_lobpcg\Launch-Pilot.ps1 -Stage Verify -Private $Common.Private
    Get-Content "$($Common.Private)\protected-cpu-check\baseline.json"
    Get-Content "$($Common.Private)\protected-cpu-check\local\integrity.json"
    Get-Content "$($Common.Private)\protected-cpu-check\local\environment.json"

Expect device cpu, actual worker account LobWorker, matching upstream and local numerical outputs, and equal before/after fingerprints. Performance timing from this smoke is diagnostic only. No GPU command is authorized by this implementation review.

### Windows credentialed Python startup

The original credentialed launch failed in CPython 3.10.6 before the worker harness ran. A startup-only matrix under LobWorker passed in a direct session. Under alternate credentials it passed with a scrubbed process environment, both with and without profile loading. It failed with `-UseNewEnvironment` in both profile settings. A native probe reproduced `CryptAcquireContextW` error `0x8009001D` (`NTE_PROVIDER_DLL_FAIL`) in the failing environment, where `SystemRoot` was absent. The probe did not isolate `SystemRoot` from the other environment differences.

The launcher retains only allowlisted Windows system variables, sets PATH to the system directory and starts under the same LobWorker credentials without loading a user profile. Python still uses isolated mode, disables bytecode writes and retains hash randomization. This change does not require a new runtime seal or ACL change. Keep the original failed CPU directory and use a new researcher-private directory for every retry.

### Corrected CUDA device check

The first GPU reproduction on runtime-v1 recorded an upstream grid warm-up that returned from the solver but failed the harness's device check before eigenpair export. The sealed worker compared `cuda:0` with the unindexed request `cuda`. Runtime-v2 resolves an unindexed CUDA request with `torch.cuda.current_device()` and then requires both returned tensors to match the resulting device exactly. Explicit CUDA indices and CPU requests retain their original device. This changes only the execution harness.

The pinned solver's `update_converged_count` counts consecutive converged columns in the working block. `stop_iteration` accepts a count at least as large as `k`, and the solver returns the first `k` pairs. A native count of 18 for the 28-column grid block with `k=17` is consistent with those rules. Independent validation still applies to the exported 17 eigenpairs.

Use `-RuntimeName runtime-v2` with the setup and live worker probe scripts for that tree. Use its own fingerprint and a fresh researcher-private reproduction directory. Keep the runtime-v1 tree and its failed 18-entry ledger.

### Rollback and boundaries

Stop use of the new runtime on any setup, ACL, fingerprint or import failure. Close all restricted worker processes and keep the failed tree and CPU receipts for review. The launcher is selected by an explicit WorkerPython and runtime pin. Clear those arguments or environment settings and stop before candidates; do not fall back to the writable installation. Because the original installation, existing ACLs, and private data were never modified, no in-place ACL rollback is needed. A later cleanup may remove the isolated new tree only after separately reviewing its path and preserving evidence.

The proposal adapter now pins gpt-6.2-sol and medium effort and disables apps, plugins, hooks and web search. It verifies the CLI version and an empty MCP configuration, uses the separate account-local Codex home, and requests workspace-write only for proposal work. After review, distribute only the revised public adapter to each isolated workspace and retain the prior copy in researcher-private evidence. Do not launch it during runtime validation.

This addresses persistence inside the experiment's runtime and ordinary caches. Arbitrary code could still try to modify an account profile, registry state, or launch a child process. The feasibility pilot requires manual candidate review for writes outside the job, subprocesses, or benchmarking manipulation. Stronger disposable OS identity and descendant containment are prerequisites for unattended adversarial code, not part of this pilot.
