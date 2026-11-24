# Controlled LOBPCG parameter search

This campaign tunes settings of the upstream PyTorch 2.11.0+cu126 solver. It uses float64, the smallest eigenpairs, and the independent gates in the [experimental protocol](../Research_Experimental_Protocol_v1.md). All GPU commands below are for manual execution.

## Workloads and resource checks

| Group | Workload | Order | Nonzeros | k | GPU preflight MiB, rounded up | Host preflight MiB, rounded up |
|---|---|---:|---:|---:|---:|---:|
| Small | Dirichlet 32 × 40 | 1,280 | 6,256 | 8 | 515 | 131 |
| Small | Gaussian | 1,024 | 1,048,576 | 5 | 522 | 193 |
| Medium | Archived Dirichlet 48 × 60 | 2,880 | 14,184 | 8 | 519 | 135 |
| Medium | Dirichlet 64 × 80 | 5,120 | 25,312 | 8 | 523 | 140 |
| Medium | Gaussian | 2,048 | 4,194,304 | 10 | 550 | 387 |
| Larger, held out | Dirichlet 128 × 128 | 16,384 | 81,408 | 17 | 585 | 174 |
| Larger, held out | Gaussian | 4,096 | 16,777,216 | 20 | 661 | 1,161 |

The five-point grid is the Kronecker sum of Dirichlet second differences. Its exact spectrum is the sum of the two axis spectra, with axis values 4 sin²(πj/[2(m+1)]). Refining the grid makes the low modes more closely spaced. The square workload requests the full repeated cluster at ranks 16 and 17. The other grids preserve local scaling dimensions and k where applicable. The analytic eigenspace check follows the angle-based comparison in [Knyazev (2001), §§7 and 10](https://epubs.siam.org/doi/10.1137/S1064827500366124).

Gaussian entries are exp(−‖x_i−x_j‖²/2). The three sizes and k follow the smallest-end tests in Kressner, Ma and Shao. Their Gaussian experiment uses uniform LAPACK feature vectors of dimension n, padded blocks, and Cholesky-based preconditioning. Here the eight features, NumPy seed 42, solver, precision policy and hardware follow the local adaptation. The resulting low-end gaps are measured from the local spectrum. These are kernel matrices with full storage and clustered small eigenvalues. The rotated dense pilot represents a different experiment. See [Kressner, Ma and Shao, §§5.1 and 5.4, Eq. (8), Table 1 and Fig. 4](https://arxiv.org/pdf/2302.12528).

Seed 43 screens and reproduces the exact archived initial block for the 48 × 60 control. Seeds 42 and 44 extend the protocol's initialization set in confirmation. Seeds 45 and 46 are exploratory held-out initializations. New initial blocks use one stream per seed with columns drawn contiguously, so increasing the block preserves the prefix. Seeds are replicates of algorithm initialization, while three successive timings within a seed measure runtime variation on identical input. Held-out sizes were used in historical investigations. They are held out from this campaign's promotion and ranking and should be described as such.

The GPU estimate includes COO storage at 24 bytes per nonzero or dense storage at 8 bytes per entry, the scaling runner's workspace model, up to 25 preconditioner entries per grid row, and 512 MiB headroom. Host estimates include dense copies and LAPACK workspace allowance, CSR storage and working blocks, and 128 MiB slack. These are policy estimates. Live checks can skip any attempt, and allocator peaks describe PyTorch rather than whole-board usage. The largest dense input alone is 128 MiB. Budget 2 GiB local disk for inputs, exports, summaries and retry headroom, plus a separate backup. Repeated interruptions can increase disk use.

## Parameter choices

| Candidate | Change from control | Basis |
|---|---|---|
| control | ortho, k columns, 900 updates, native tolerance 5e-9, no preconditioner | Exact solver settings of the validated 48 × 60 seed 43 diagnostic. Observed stop at 462 supports this control on that fixture. |
| cap300 | cap 300 | Historical scaling cap and negative control for budget exhaustion. |
| cap1800 | cap 1800 | Exploratory doubling of 900 to test slow convergence within a bounded budget. |
| scaled | tighten native tolerance using the reference norm | Exact-arithmetic sufficient bound for the absolute residual gate when a pair meets the native test and the block passes orthogonality. |
| padded | block ceil(8k/5) | Published Gaussian width ratio. Transfer to grid workloads is exploratory. |
| padded-scaled | combine wider block with derived tolerance | Tests interaction between the search space and stopping criterion. |
| basic | grid only, upstream basic path | Matched control for the preconditioner path. |
| basic-neumann3 | basic plus four-term grid inverse approximation | Mathematically derived SPD polynomial. Degree 3 is an exploratory carryover from the convergence diagnostics. |

The scaled tolerance is min(5e-9, 1e-7/[2 ‖A‖₂ sqrt(1+1e-8)]). The native starting-block norm estimate and the magnitude of a Ritz value are each at most ‖A‖₂ in exact arithmetic, while the orthogonality gate bounds column norms. The bound addresses one residual at native stopping and gives no convergence guarantee. Record native status separately from the three independent gates. Backward error uses the standard problem specialization of [Duersch et al. (2018), §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458). Their §4.1 treats basis conditioning. [Nottoli et al. (2023), §§2, 3.1.3, 3.2 and 4.4](https://link.springer.com/article/10.1007/s00214-023-03010-y) discusses the gap beyond the block, locking, orthogonalization, and application-specific preconditioning.

With Q = I − A/8 the preconditioner is (I + Q + Q² + Q³)/8. The grid spectrum lies in (0,8), so its polynomial is positive. Its inverse approximation satisfies I − MA = Q⁴. It can be weak on very small eigenvalues. The pinned [PyTorch source, _update_basic and _update_ortho](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L856-L965) applies iK in basic. This changes the mathematical iteration through an upstream parameter. The tolerance and cap change stopping, and padding changes the search space. All candidates use the shipped implementation.

## Search and measurement

| Phase | Maximum measured | Maximum warmups | Decision |
|---|---:|---:|---|
| Screen | 22 | 22 | One seed on three cases. Promote up to two candidates with a valid solve per family, plus control. |
| Confirm | 90 | 15 | Five cases, two new seeds and three repeats. Freeze the highest-ranked candidate per family with any valid measurement. |
| Held out | 24 | 4 | Evaluate frozen candidate and control on new sizes and seeds. Deduplicate if control wins. |
| Total | 136 | 41 | Actual counts depend on promotion and retries. |

Ranking prioritizes number of valid measured solves, then median time to valid solution, then candidate ID. Within a stage and family each candidate has the same slots. A valid solve requires native convergence and independent PASS, with backward and subspace metrics reported without additional gates. A frozen winner may still have failures. Report its coverage and held-out outcomes even if they are poor. If a family has zero valid solves, its winner is null and only the control is evaluated there. Selection is written before holdout and checked on resume. Freeze this record, configuration, inputs and hashes for later comparisons. A candidate chosen on zero valid measurements cannot be presented as tuned.

This is screening followed by repeated confirmation, with a specified subset of interactions. The dry-run emits all conditional slots and their bounds. Testing all eight candidates wherever eligible in every stage of this same design would require 322 measured solves, versus at most 136 with promotion. This saves measurements, at the cost of potentially eliminating a configuration that works better on a larger workload or another seed. This campaign also leaves untested interactions between caps, block size and preconditioning.

Each candidate and workload gets one warmup per stage. Candidate order reverses on alternating seed/repeat parity to reduce systematic order effects. CUDA work is serialized within a campaign. Synchronization brackets the solver measurement. Timing records fixture load and reference construction, preconditioner setup, upload, solver, download, and CPU validation. The primary time includes fixture access, so the warmup also builds any missing reference archive. Export, hashing of results, and telemetry subprocesses are excluded. Record profiler work separately. The tracker reads iteration counters and checks stop requests without transferring residuals.

The archived control median was 1.55 s solver wall time at 462 updates. Linear iteration extrapolation for that fixture gives about 3 s at cap 900 or 6 s at cap 1800. Dense cases and CPU reference builds have unknown cost on this machine. For planning, 177 attempts averaging 10, 30 or 120 seconds imply about 30 minutes, 1.5 hours or 5.9 hours, plus first-time reference construction and monitoring overhead. These scenarios are not measured forecasts or wall-time limits. Start with the 44-attempt screen, then use its measured times and observed limits to budget the expansion.

## PowerShell from repository root

    $Python = '.\.venv\Scripts\python.exe'
    & $Python -m gpu_autotune.run --plan
    $Run = 'artifacts/gpu-autotune/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
    $Run
    & $Python -m gpu_autotune.run $Run --through screen
    & $Python -m gpu_autotune.run $Run --resume --through confirm
    & $Python -m gpu_autotune.run $Run --resume --through holdout
    & $Python -m gpu_autotune.dataset $Run

To monitor in a second terminal, set its $Run to the printed path.

    Get-ChildItem -LiteralPath $Run -Filter 'attempt-*.json' | Sort-Object LastWriteTime -Descending | Select-Object -First 5 | Get-Content
    nvidia-smi -l 2

Use Ctrl+C in the runner or request a stop from that second terminal.

    New-Item -ItemType File -Path (Join-Path $Run 'STOP') -Force

After the process exits, clear the sentinel if present and resume through the desired stage.

    $Stop = Join-Path $Run 'STOP'
    if (Test-Path -LiteralPath $Stop) { Remove-Item -LiteralPath $Stop }
    & $Python -m gpu_autotune.run $Run --resume --through holdout

Resume retains interrupted rows and retries those slots with new attempt IDs. A stale RUNNING row from a terminated process becomes INTERRUPTED. Completed, failed, and resource-skipped rows are final for that campaign. Driver calls and CPU reference computations can delay stop handling. The output-directory lock rejects concurrent writers. Launch one campaign per GPU. Resume requires the same commit, source hashes, configuration, GPU and recorded package/driver identity.

## Dataset and later agent experiments

Keep run.json, per-attempt checkpoints, attempts.jsonl, attempts.csv, selection records, input archives, eigenpair exports and manifest.json together. JSONL preserves nested fields and CSV encodes them as JSON cells. Per-attempt checkpoints are authoritative; CSV, JSONL and the manifest are refreshed on graceful exit. The verifier checks the archived hashes and reruns CPU validation on exported eigenpairs. Back up the complete directory after the runner exits, then verify the copy.

    $Backup = Read-Host 'Enter an existing backup parent directory on another drive'
    $Copy = Join-Path $Backup (Split-Path -Leaf $Run)
    if (Test-Path -LiteralPath $Copy) { throw 'Backup destination already exists' }
    Copy-Item -LiteralPath $Run -Destination $Copy -Recurse
    & $Python -m gpu_autotune.dataset $Copy

The ledger schema provides the later feedback interface. Freeze candidate, input and validator hashes first. Give both agent arms identical starting revisions, training cases, hardware, GPU time, proposal/solve budgets and repeat counts. The runtime-only arm receives timing and execution state with validation fields and validity-conditioned timings withheld. The correctness arm also receives validation outcomes and numerical metrics. Apply the same hidden independent validator to both arms and run a common held-out evaluation with no tuning feedback. Preserve failed attempts in both arms and report validity coverage alongside time to valid solution. No agent loop is part of this campaign.
