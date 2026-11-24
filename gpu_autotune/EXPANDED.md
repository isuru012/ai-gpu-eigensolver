# Expanded grid autotuning campaign

## Audit of the original campaign

The saved configuration and stage selections reproduce exactly the 142 checkpoint IDs. All three configured stages completed. This was the full original adaptive campaign, a bounded first study whose conditional upper limit was 136 measurements and 41 warmups.

| Stage | Workloads and candidates | Seeds | Measured | Warmups |
|---|---|---|---:|---:|
| Screen | 32×40 and 48×60 grids each tested control, cap300, cap1800, scaled, padded, padded-scaled, basic and basic-neumann3. Gaussian 1024 tested the first six. | 43 | 22 | 22 |
| Confirm | 32×40, 48×60 and 64×80 grids each tested control, padded and padded-scaled. Gaussian 1024 and 2048 tested control. | 42, 44 | 66 | 11 |
| Held out | 128×128 grid tested control and padded-scaled. Gaussian 4096 tested control. | 45, 46 | 18 | 3 |

Grid k was 8 except for k=17 on the square; Gaussian k was 5, 10 and 20. Confirmation and holdout used three repetitions per seed. The 106 measurements produced 73 valid solves. The first attempt start to last attempt finish spanned 7 min 20.57 s, including gaps between launches and excluding initial process setup and final verification. Solver intervals sum to 405.08 s and recorded end-to-end intervals to 418.66 s, both including warmups. The directory contains 233,779,726 bytes.

The winning grid candidate uses upstream PyTorch 2.11.0+cu126 ortho, float64, the smallest eigenpairs, no preconditioner, 900 steps and width ceil(1.6k). Widths were 13 for k=8 and 28 for k=17. The tolerance formula is min(5e-9, 1e-7/[2‖A‖₂ sqrt(1+1e-8)]), so the actual tolerance on every grid was 5e-9. The grid evidence supports widening. It does not isolate any benefit from tightening the tolerance. The Gaussian family had no winner.

## Expansion

Hold both original control and frozen winner as anchors throughout. Promote up to two other valid candidates from screening and carry the confirmation winner into holdout alongside both anchors. Keep the original independent gates. See the [original design and metric definitions](README.md).

| Workload | Role | k | Analytic cutoff gap | Rationale |
|---|---|---:|---:|---|
| 48×60 | Screen and confirm | 8 | 1.084e−3 | Archived control and anchor for cross-study comparison |
| 96×120 | Screen and confirm | 16 | 1.800e−3 | Double both sides and double the number of requested modes |
| 128×128 | Screen and confirm | 17 | 1.779e−3 | Reuse the previously tested complete boundary cluster |
| 192×240 | Confirm | 32 | 3.527e−4 | Quadruple both original sides and request four times as many modes |
| 160×200 | Holdout | 24 | 4.836e−4 | Fresh intermediate grid at the same aspect ratio with an intermediate k |
| 256×256 | Holdout | 33 | 2.983e−4 | Double both square-grid sides, approximately double k, and use a positive cutoff gap |

The new matrices use the same unscaled five-point Dirichlet stencil and analytic sine references. All cutoffs were checked on the CPU. These sizes and k values are exploratory scaling choices, not published test points. Varying k and dimension together challenges robustness. It does not isolate their effects. The fresh holdouts test interpolation on the rectangular family and extrapolation on the square family. They are exposed by this campaign and cannot serve as hidden test cases for later agents.

| New contrast | Justification |
|---|---|
| Width ratios 1.25 and 2.0 | Bracket the original 1.6 ratio. The smaller width reduces workspace and projected problem size. The larger width probes whether including more nearby modes helps enough to justify its cost. |
| Caps 450 and 1800 with width 1.6 | Half and double the anchor budget. The shorter cap probes early exhaustion near the archived 462-step control stop. The longer cap probes whether refined grids simply need more steps. |
| Tolerance factor 0.1 at widths 1.6 and 2.0 | One decade tighter than the anchor probes the cost of extra native accuracy and its interaction with width. The independent acceptance criteria stay fixed. |
| Padded basic and padded basic with Neumann3 | Matched width and tolerance isolate the effect of the existing grid preconditioner within the upstream basic method. The polynomial is SPD on this stencil and is already represented in the original protocol. |

The reference 1.6 ratio is an adaptation of Gaussian padding in [Kressner, Ma and Shao, §5.4 and Fig. 4](https://arxiv.org/pdf/2302.12528). The importance of the gap beyond the block and stable basis construction motivates the width contrast. See [Nottoli et al., §§2 and 3.2](https://link.springer.com/article/10.1007/s00214-023-03010-y). Backward error remains a diagnostic as in [Duersch et al., §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458). The subspace comparison follows [Knyazev, §10](https://epubs.siam.org/doi/10.1137/S1064827500366124). None of these sources prescribe the new numerical settings.

Screen with seeds 43 and 47 for exact anchor continuity plus a fresh draw. Confirm with 48–50 and evaluate with 51–53. Three initialization replicates per later stage give a basic sensitivity check. Three timing repetitions within each seed quantify repeatability and should not be treated as three independent numerical replicates.

## Resources and execution

The expanded study covers ten grid candidates, six grids and eight distinct seeds. It allows up to 258 measured solves plus 52 warmups before retries, versus 106 plus 36 completed originally. The largest modeled preflight is 1,184 MiB GPU including reserve and 455 MiB host, versus original plan maxima of 661 and 1,161 MiB. The previously observed 6,103 MiB free VRAM is a snapshot. The runner measures live free GPU and host memory, telemetry and allocator peaks. Resource skips remain recorded.

At most about 1.35 GiB of raw eigenvector payload is planned for the expansion before compression, inputs, metadata or retries. Allow 3 GiB for the run and another 3 GiB on the backup target. At mean attempt times of 5, 15 and 45 s, 310 attempts would take roughly 26 minutes, 78 minutes and 3.9 hours, plus overhead. These are planning scenarios. Larger blocks, cap hits and WDDM variability can move actual times outside them.

From the repository root:

    $Python = '.\.venv\Scripts\python.exe'
    & $Python -m gpu_autotune.run --config expanded --plan
    $Expanded = 'artifacts/gpu-autotune-expanded/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
    $Expanded
    & $Python -m gpu_autotune.run --config expanded $Expanded --through holdout
    & $Python -m gpu_autotune.dataset $Expanded

Use --through screen for an intentional staged launch, then use --resume --through holdout. Monitor from another PowerShell terminal with nvidia-smi -l 2 and inspect attempt JSON files. Ctrl+C requests checkpointed interruption. After exit, resume with:

    & $Python -m gpu_autotune.run --config expanded $Expanded --resume --through holdout

The original runner's STOP sentinel also works. Clear it after the process exits and before resuming. The same commit and source hashes are needed for resume. The completed original archive stays CPU-verifiable. Back up the whole expanded directory, including fixtures, eigenpairs, attempts, selections and checksum manifest, and verify the backup before using it as the research record.

Run the expansion if the intended claim spans grid scale, block width and seed. The original study already supports a narrowly scoped grid implementation comparison at the frozen configuration. More broad search has diminishing value once the selected settings are stable across confirm and fresh holdouts. Gaussian convergence warrants a separate preconditioning study if the eventual claim needs dense kernel coverage. More repeats of unsuccessful Gaussian settings would not provide a reliable time-to-valid baseline.
