# Controlled Codex LOBPCG implementation study

Status: framework and CPU feasibility checks. The GPU reproduction, agent integration under separate credentials, private holdout creation, and full comparison require operator execution. Upstream solver code and scientific gates are unchanged.

## Frozen inputs and implementation

The repository-local vendor file is a byte-for-byte copy of torch/_lobpcg.py from the installed PyTorch 2.11.0+cu126 wheel, revision 70d99e998b4955e0049d13a98d77ae1b14db1f45. Keep the accompanying wheel license and recorded SHA-256 values. The installed package remains the upstream comparator. Use only forward, no-grad ortho for B=I. Dependencies still come from the pinned wheel. [Upstream source at the recorded revision](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/_lobpcg.py)

| Development fixture | Requested eigenpairs | Width | Native tolerance | Cap |
|---|---|---:|---:|---:|
| Archived 128×128 Dirichlet | Smallest 17 | 28 | 5e−9 | 900 |
| Archived Fashion 2048 | Largest 8 | 13 | 1.436359309361816e−10 | 900 |
| Archived Fashion 4096 | Largest 8 | 13 | 7.210835109480208e−11 | 900 |

Use the archived matrix digests and paired FP64 initialization seeds 71 and 72. Changing starts tests repeatability and requires fresh upstream and local qualification. Keep the three independent thresholds at 1e−7 absolute residual, 1e−5 maximum eigenvalue error, 1e−8 Frobenius orthogonality. Keep backward error and invariant-subspace diagnostics. Native convergence is recorded separately. No shift, preconditioner, new multiply, or mixed precision enters this study. [Existing experimental protocol](../Research_Experimental_Protocol_v1.md) · [Source locations and multiplication feasibility](MATMUL_REVIEW.md)

The CPU smoke fixture is a small synthetic diagonal case with native tolerance 1e−10, chosen independently of GPU settings. A preliminary smoke run with 5e−9 stopped natively on both paths at 52 iterations and exceeded the absolute residual gate. This failure remains local. The stricter CPU smoke configuration passed with identical outputs. GPU baseline reproduction is a prerequisite, not an observed result. The reproduction compares both paths on independent validation, native iteration counts, eigenvalues and subspaces, and records paired runtime ratios. Investigate ratios more than 20% from parity before authorizing proposals. This is a provisional diagnostic for instrumentation differences, not a speedup criterion or proof of equivalence. Repeat with process order reversed if cold-start or drift is suspected.

## Broker, intervention and isolation

Use two matched agent workspaces in each replicate, each with its own isolated Codex context and credentials. Supply the same solver copy, task prompt, model ID, effort, CLI build and tool policy. The adapter uses ephemeral one-proposal invocations. Carry memory via the selected parent code and the explicitly permitted feedback, not a shared agent history. The adapter records raw CLI JSONL, prompt, settings, status, elapsed time and usage where returned. The CLI does not report an authoritative price here, so cost remains null. Pinned model access and live inference were not tested. The installed Windows binary reported codex-cli 0.171.0-alpha.13.2 and advertised exec, JSON, ephemeral and sandbox flags. [Official noninteractive examples](https://developers.openai.com/blog/eval-skills)

- Run the adapter inside a separate non-admin Windows account or a separate VM per arm, with no shared home, repository, artifacts, credentials, connectors or experiment mounts. Confirm that each account cannot read the host ledger, the other arm, hidden references, or the holdout. Codex workspace-write and Python subprocesses alone are not read isolation. Use an otherwise empty workspace. Transfer only the reviewed parent solver and the broker's feedback packet in, then the proposed solver and recorded transcript out.
- The broker runs privately as the operator. It is designed for reviewed solver code. Candidate evaluation uses a subprocess and stages only the operator and starting block. A subprocess is not a security boundary against malicious code running with the broker account's permissions. Inspect changes before execution. Reject file access, subprocesses, extra dependencies, changes to the tracker contract or benchmark manipulation. For an unattended study, add a separate restricted execution identity with no private dataset access and a killable process tree. Do not use unattended execution of unreviewed candidates in this prototype.
- A receives compilation status, raw execution status, solver wall time and upload-to-host-return time. A returned invalid result still has raw timing. A receives no validation-derived acceptance, native counts, eigensolver iterations, warnings, logs, ranks, or time-to-valid fields. B receives the same runtime packet plus independent metric values, native counts and CPU smoke diagnostics. A and B both run the private CPU smoke and private independent GPU validator. The smoke result does not gate GPU timing. Release feedback in common scheduled windows so success-dependent validation time is not an observable signal. Keep nomination and its eligibility constraints private until both arms terminate.
- Record every submitted proposal, including compile errors, agent errors from a supplied transcript, interrupted workers, and numerical failures. Resume by submitting another slot using the same session identity, with either the original or an explicit immutable parent. Pointing to an earlier parent implements rollback without deleting attempted code. A STOP file in the private session asks the worker to exit at a tracker boundary. A worker timeout has up to five seconds of exit grace. A broker interruption can consume a conservative full-slot budget. The GPU lock coordinates launches from the same host account, so use one operator and run serially.

## Preregister before launching

Three matched replicates, ten proposals per arm per replicate, one warmup and three measurements per seed and workload per proposal. Treat three matched replicates as exploratory, not as power for a general claim. Two starts separate some numerical sensitivity from repeated time noise. Match 30 minutes worker elapsed GPU-stage budget per arm plus a 15-minute proposal-generation ceiling per proposal. Reserve operator time separately. The pilot uses one seed, two measurements, at most two proposal slots and five minutes GPU-stage budget per arm. The full envelope is 60 proposals, 1,440 GPU attempts including 360 warmups, and up to three aggregate GPU-stage hours, plus reproduction, final evaluation, CPU validation, agent generation and human review. Size a private disk allocation of at least 3 GiB for archived pair data, transcripts, and staging. Measure the pilot before extending. If serial launch order is balanced, preassign A/B or B/A by replicate and alternate the within-pair order across iterations. Use the same version and temperature/power policy on the one RTX 3060 Ti.

After closing both arms, select independently by the smallest geometric mean of per-workload median upload-to-host-return time relative to the verified local baseline, among candidates passing every independent and native check. Compare against the baseline too, with ties broken by earliest slot. Report no qualified improvement when the baseline wins. Use identical held-out qualification and metrics for each nominee and the upstream-equivalent local baseline. Report paired valid-solution times, per-arm validity coverage, failures and elapsed budgets. Measure CPU validation time separately; solver and end-to-end runtime feedback excludes validator time for both arms. Freeze nominations before opening any final fixture.

The CPU-only holdout generator creates a 4096 Fashion draw from official training images excluding the exact development permutation prefix, plus a new 112×136 grid at k=17 and width 28 with a resolved analytic cutoff. It uses two independent private starts. It writes a SHA-256 commitment to the sealed metadata so the evaluator can verify it later. Store its directory outside both agent accounts before initiating agent tuning. The generator is supplied; no sealed dataset or hidden seed was created in the shared workspace.

## PowerShell feasibility workflow

Run from the repository root as the researcher. Choose an output root that is private from both agents. Use a fresh root when changing settings or after a failed reproduction.

```powershell
$Py = '.\.venv\Scripts\python.exe'
$ID = [guid]::NewGuid().ToString('N')
$Cpu = "artifacts/ai-lobpcg/cpu-$ID"
& $Py -m ai_lobpcg.broker baseline $Cpu
& $Py -m ai_lobpcg.broker verify $Cpu

$Private = Read-Host 'Absolute experiment directory readable only by the researcher'
& $Py -m ai_lobpcg.broker baseline "$Private/reproduction" --device cuda --approve-gpu --pilot
& $Py -m ai_lobpcg.broker verify "$Private/reproduction"
Get-Content "$Private/reproduction/baseline.json"
```

Check the reproduction results before authorizing a proposal. For the first isolation rehearsal, use one operator-prepared unchanged copy and one deliberately invalid smoke candidate. Inspect each broker packet before transferring it. For actual CLI feasibility, copy propose.py and the vendor solver into an agent-only account or VM. On that account use its own Python/Codex installation and send only its approved feedback file.

```powershell
$Model = Read-Host 'Preregistered Codex CLI model ID'
python .\propose.py .\slot-001 --start .\solver.py --model $Model --effort medium
```

Review the exported solver and transcript. Back on the researcher account, use the following with an intake directory outside any agent-readable private artifacts. Repeat with condition B in its own directory, the same model and the other agent's intake. For a subsequent proposal, optionally supply --parent proposal-001 with the corresponding parent copy supplied to the adapter. Transfer only feedback.json after review. A compile error or recorded agent error still occupies a slot.

```powershell
$Intake = Read-Host 'Path to the reviewed proposal and transcript'
& $Py -m ai_lobpcg.broker submit "$Private/A" --condition A --model $Model --device cuda --approve-gpu --pilot --baseline "$Private/reproduction" --candidate "$Intake/solver.py" --transcript "$Intake/transcript"
& $Py -m ai_lobpcg.broker verify "$Private/A"
```

Before a full study, remove --pilot from both reproduction and submission and use a separate private root. Generate the holdout before agent execution, save the emitted digest in a preregistration, and withhold it as appropriate. After both arms close, nominate and validate the candidate file matches the recorded SHA-256. Then run final evaluation of each frozen arm and the local baseline in separate fresh directories.

```powershell
$Seal = & $Py -m ai_lobpcg.holdout "$Private/sealed"
# Save $Seal in the preregistration, then run the agent comparison before nomination.
& $Py -m ai_lobpcg.broker nominate "$Private/A" --baseline "$Private/reproduction"
$Winner = Get-Content -Raw "$Private/A/nomination.json" | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $Winner.solver -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Winner.sha256) { throw 'Nomination source changed' }
& $Py -m ai_lobpcg.broker final "$Private/final-A" --candidate $Winner.solver --heldout "$Private/sealed" --seal-sha256 $Seal --device cuda --approve-gpu
& $Py -m ai_lobpcg.broker verify "$Private/final-A"
```

Each evaluation stores synchronized timing, row-by-row machine-readable results, warnings, child logs, exported eigenpairs, candidate and parent source, diff and hash inventory, plus accepted and failed validations. Keep private paths, artifacts, traces and heldout arrays out of Git. Check manifests before analysis or backup. The local GPU and CLI authenticated run are explicitly pending the feasibility stage.

For the restricted Windows pilot use [PILOT_WINDOWS.md](PILOT_WINDOWS.md) and Launch-Pilot.ps1. CUDA submissions in pilot mode require the alternate worker account.
