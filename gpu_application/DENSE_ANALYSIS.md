# Dense application campaign analysis

The CPU audit verified 585 manifest file entries across 14 archives and independently revalidated 241 eigenpair exports. The consolidated ledger contains 256 rows and stores the campaign ID, archive type and original relative path alongside the unmodified attempt fields.

| Archive group | CPU preparation | GPU qualification or diagnostics | GPU warmups | Other GPU measurements |
|---|---:|---:|---:|---:|
| Development C1 plus C2 | 8 prepared | 2 checksum errors and 1 missing-file skip are separate blocked holdout setup rows | 24 valid | 184 valid, including 8 per-workload qualification rows |
| Linked Fashion 8192 holdouts | 2 prepared | 2 valid | 4 valid | 24 valid |
| Original Fashion 2048 | 1 prepared | 1 invalid | 0 | 0 |
| Fashion 2048 recovery | 1 prepared | 2 valid | 0 | 0 |

Thus the development total is 208 valid GPU solves, and the continuation total is 30, including 24 held-out measurements. Each continuation independently verified 38 files and 15 exports. The original stopped natively at 14 iterations and failed the 1e-7 absolute residual gate. The recovery runs, missing input, and checksum errors remain in the dataset.

## Timing and numerical results

The [per-seed summary](dense-per-seed.json) records all three individual samples, median, median absolute deviation (MAD), range, convergence counts, solver wall time, residual, eigenvalue and orthogonality errors, backward error, subspace error, allocator peaks, and paired speedup. Pairing matches case, campaign, seed and repeat. Values below are medians of six valid time-to-solution samples unless a seed is specified. Blank coverage cannot be counted as a failure or treated as an equally repeated observation.

| Workload | Campaign | Width 8 | Width 10 | Width 13 | Width 16 |
|---|---|---:|---:|---:|---:|
| Fashion 2048 | C1 | 0.138108 | — | 0.101952 | 0.092511 |
| Fashion 2048 | C2 | 0.148996 | 0.121963 | 0.108090 | — |
| Fashion 4096 | C1 | 0.292413 | 0.231512 | 0.236096 | — |
| Fashion 4096 | C2 | 0.281835 | 0.233401 | 0.233352 | — |
| Fashion 8192 | C1 | 0.888090 | 0.736526 | — | — |
| Fashion 8192 | C2 | 0.891615 | — | 0.803478 | — |
| Rotated 2048 | C1 | 0.159943 | 0.143765 | 0.178715 | — |
| Rotated 2048 | C2 | 0.170049 | 0.146560 | 0.186014 | — |
| Rotated 4096 | C1 | 0.299096 | 0.306953 | 0.403083 | — |
| Rotated 4096 | C2 | 0.314049 | 0.293531 | 0.404125 | — |

Width 13 cut Fashion 4096 convergence from 17/19 to 11/12 iterations at seeds 54/55. Width 10 took 13/15. The same input digests and iteration counts recur across campaigns. At seed 54 width 10 had lower median time than width 13 in both campaigns (C1 0.22271 vs 0.22985 s, C2 0.21180 vs 0.23033 s). At seed 55 width 13 led in both (C1 0.23736 vs 0.24425 s, C2 0.23561 vs 0.27609 s). Pooled medians selected width 10 by about 4.58 ms in C1 and width 13 by only 0.049 ms in C2. Width 10 pooled MAD was approximately 10.8 ms and 24.7 ms, versus 2.0 and 2.6 ms for width 13. A repeatable seed-dependent crossover and timing dispersion explain the pooled reversal. Two campaigns and two seeds cannot establish a universal winner or identify the hardware cause of variation.

On 8192, comparable median paired speedups versus the same campaign's width 8 reference were 1.171× and 1.246× at C1 seeds 61/62, and 1.094× and 1.122× at C2 seeds 61/62. The two frozen winners were evaluated in separate sessions. Use their within-campaign controls in the primary comparison. Width 16's apparent advantage at 2048 rests on one campaign's confirmation only. Width 13 is slower on the rotated cases, where iteration count is similar across widths.

| Width | Valid Fashion confirmation and held-out samples | Worst absolute residual | Worst eigenvalue error | Worst orthogonality | Worst backward error |
|---|---:|---:|---:|---:|---:|
| 8 | 36 | 2.077e−8 | 1.307e−12 | 1.164e−14 | 5.966e−11 |
| 10 | 24 | 6.926e−9 | 1.819e−12 | 9.688e−15 | 2.332e−11 |
| 13 | 30 | 2.061e−8 | 2.274e−12 | 1.078e−14 | 4.695e−11 |
| 16 | 6 | 8.794e−9 | 4.547e−13 | 9.621e−15 | 2.526e−11 |

Maxima reflect different workload coverage. At 4096, peak allocated memory was 139.13, 139.51 and 140.21 MiB for widths 8, 10 and 13. At 8192 it was 525.14 MiB for width 8, 526.39 MiB for width 10 and 528.27 MiB for width 13. The additional workspace is small relative to dense matrix storage. Reserved allocator peaks and per-seed subspace errors are in the machine-readable summary.

## Freeze for implementation research

Preserve both historical winners. For a common Fashion baseline, require complete valid confirmation coverage on both Fashion development sizes in both campaigns. Compare eligible settings by median of the four equally weighted workload/campaign median time ratios relative to width 8. Only widths 8 and 13 meet the coverage rule, and width 13 beats width 8 in all four cells. Freeze width 13 for Fashion profiling and eventual agent comparison. The rule is conservative and retrospective. It does not claim width 13 beats unconfirmed treatments. Use the existing independently validated unmodified grid configuration as the separate sparse baseline, shared by both arms. Parameter tuning gains are reported separately from future implementation gains.

## Profiling and controlled agent design

Profile the qualified 48×60 Dirichlet grid, the tuned 128×128 grid and Fashion 2048/4096 from one saved campaign. Use two warmups and a separate CPU/CUDA capture. Inspect kernel and operator tables, solver regions, allocator changes, and release gaps around scalar reads and eigendecomposition. Record whether CUDA events were actually captured. Summed event time can overlap and does not equal wall time. The profiling runner independently revalidates the archived case and requires six valid confirmation measurements for the selected candidate. See [pinned PyTorch LOBPCG source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py) and [PyTorch profiler documentation](https://docs.pytorch.org/docs/2.11/profiler.html).

Use the traces to decide whether to investigate dense block products and allocations, sparse COO format conversions and SpMM, or CPU dispatch and synchronization from scalar reads, projected eigensolves and convergence checks. Reuse buffers or reduce redundant framework operations in a separate implementation fork. Custom fused reductions or layout-specific sparse kernels need a separate reference comparison. Mixed precision would change numerical behavior and belongs in a separately controlled study that keeps independent FP64 validation.

From PowerShell at the repository root:

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Tag = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
$Root = 'artifacts/gpu-implementation-profile/' + $Tag
$Dense = 'artifacts/gpu-application-dense/20261124-175120-c89692f5bfe749659220531f2b711115'

$SmallGrid = "artifacts/gpu-valid-baseline/profile/$Tag"
& $Python -m gpu_valid_baseline.run --mode profile $SmallGrid
if ($LASTEXITCODE) { throw 'Grid capture did not qualify' }
$Grid = 'artifacts/gpu-autotune/20261124-112834-dc7b0bd621b3407f85f436b6c79fa175'
& $Python -m gpu_application.profile_grid $Grid "$Root/grid-128x128-k17"
if ($LASTEXITCODE) { throw 'Tuned grid capture did not qualify' }
foreach ($Case in @('fashion2048','fashion4096')) {
    & $Python -m gpu_application.profile_dense "$Dense/$Case" "$Root/$Case" --candidate dense-reference-padded
    if ($LASTEXITCODE) { throw "Dense capture did not qualify: $Case" }
}
```

The controlled agent study will start both arms from the same frozen source revision, archived inputs, precision, solver settings and validator. Run matched copies with the same model, context, development workloads, allowed edit scope, proposal cap and elapsed GPU budget. An initial exploratory design uses 10 proposals per arm per matched replicate, three matched replicates, and the same two fresh development seeds and three timing repeats for every candidate. Predeclare an equal wall-clock limit after profiling and stop each arm when either budget is exhausted. Randomize arm order by replicate. Runtime-only feedback receives solver and end-to-end elapsed time plus execution errors, withholding validity, validation metrics and any validity-conditioned timing. The correctness-aware arm also receives the independent metrics and gate decisions. Save the same hidden validation internally for both arms and apply it identically during final evaluation. Freeze the last nominated implementation per arm before revealing results. Final outcomes include coverage, paired time to valid solution, accuracy and failure modes. Retain all proposals and invalid runs. Do not change precision or stopping rules in this first comparison.

For fresh final inputs, reserve disjoint Fashion subsets outside the previously used sample indices, with fixed data permutations and new initialization seeds chosen before agent work, and at least one new Dirichlet grid shape plus fresh seeds. An 8192 test subset disjoint from the original test subset is impossible on that split. Use unused training examples for a disjoint input draw and label it accordingly, or a separately approved external dataset. Keep exact input arrays, indices, seeds and final feedback hidden from both arms. The current Fashion 8192 results establish parameter transfer and are not hidden agent evaluation data.

## Optional workloads and archival

The live snapshot showed 6,155 MiB GPU free and 17,386,242,048 host bytes free (about 16.19 GiB). Fashion 16384 is modeled at about 2,601 MiB GPU and 16.5 GiB host. Host memory was below the preflight threshold. Even if a later snapshot passes, allocate headroom for matrix construction, LAPACK reference and output. The raw matrix alone is 2 GiB. Run CPU preparation and independent reference validation separately, keeping the original gates, before considering GPU qualification. Do not use it for an agent comparison without a qualified reference.

SuiteSparse engineering cases still need authentic cached Matrix Market archives, source metadata and licenses, numeric symmetry and scaling inspection, verified sparse references with an adequately resolved gap and actual GPU qualification. bcsstk25 is especially ill-conditioned and the raw absolute residual gate may be below realistic FP64 error in its units. A distinct scale-aware protocol needs advance approval. Physical modal claims also need the matching mass or capacity matrix and generalized validation. See the [application design and official sources](README.md).

[Timing figure](dense-timing.svg) and [convergence figure](dense-convergence.svg) show individual repetitions and seed-level convergence. [Provenance](dense-analysis-provenance.json) links the archived per-case manifests, local backup and consolidated dataset hashes. Raw attempts, fixtures, eigenpairs and existing traces stay local. The new backup is a separate copy on the same drive. Use an independent drive for disaster recovery.
