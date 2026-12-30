# Stage L cost-only ablation and sparse finishing-work diagnostic

## Findings in plain English

The cost numbers changed how the solver chose precision, even though every policy made its prediction of remaining work with the same prior. The policies using the 8192 calibration costs generally saved time on dense matrices and lost time on sparse grids. On two new grids, the prediction of how much FP64 work remained was far too low. Starting in mixed precision and switching later did not beat starting and staying in FP64.

## Evidence and numerical audit

All 96 RTX 3060 Ti cost-only calls had previously passed independent revalidation. The offline cloud audit independently verified 553 checkpoint files, 32 batch manifests and all 128 FP64 eigenpair exports. The cloud cost-only block contains 24 warmups and 72 measurements. The sparse diagnostic contains 8 warmups and 24 measurements. All 128 passed both native convergence and the frozen independent gates. There were no invalid, missing, interrupted or timed-out slots in this checkpoint. The two cost-only runs total 192 valid calls, including 144 measurements.

The audit verified the sealed reservation order, original Linux absolute path bindings, fixture and source manifests, regenerated solver bytes, registered model receipts, IEEE FP32 settings, all execution and timing receipts, and the PyTorch revision. It recomputed the FP64 Euclidean residuals, eigenvalue errors, Frobenius orthogonality, backward errors and principal-angle sine. It checked the original validation times in the valid-time arithmetic. The CPU audit time is excluded from all recorded performance metrics.

| Cloud block | Max absolute residual | Max eigenvalue error | Max orthogonality error | Max backward error | Max subspace sine | Peak reserved GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cost only | 2.2144e-8 | 3.109e-15 | 5.881e-14 | 3.5553e-9 | 3.8128e-7 | 836,763,648 |
| Sparse diagnostic | 2.1887e-8 | 1.388e-15 | 5.752e-14 | 2.7358e-9 | 3.0613e-7 | 35,651,584 |

The gates remain 1e-7, 1e-5 and 1e-8 for residual, eigenvalue and orthogonality errors. Backward error and subspace sine are diagnostics. Numerical success here does not make an inaccurate forecast reliable.

## Cost-only experiment

The common prior is rho 0.6147580148959619, full FP64 prior 40 steps and F17 finishing prior 31 steps. Only the FP64 step, mixed step, cast, repair and monitor-cost inputs varied as a vector. Both 2048 donor profiles selected FP64 on both execution GPUs. Both 8192 donor profiles entered mixed precision on both execution GPUs. The cost profiles also led to distinct actual switching points on some fixtures. The experiment identifies an effect of changing the joint cost vector with the prior fixed. It cannot identify the contribution of an individual cost coefficient.

Each cell uses its three measured technical repetitions, reduced to a median. Within each rental and execution GPU, take paired per-fixture time ratios and summarize them by geometric means separately for dense and grid fixtures. A ratio above one favors donor size 8192 or donor GPU RTX 3090, depending on the contrast.

| Cost contrast | 3060 Ti dense | 3060 Ti grid | 3090 dense | 3090 grid |
| --- | ---: | ---: | ---: | ---: |
| 8192 vs 2048, 3060 Ti donor | 1.640 | 0.797 | 1.281 | 0.790 |
| 8192 vs 2048, 3090 donor | 1.523 | 0.863 | 1.316 | 0.872 |
| 3090 vs 3060 Ti, 2048 donor size | 1.059 | 0.994 | 0.998 | 0.987 |
| 3090 vs 3060 Ti, 8192 donor size | 0.984 | 1.076 | 1.025 | 1.091 |

The timing ratios use time to a valid solution, defined as upload-through-host-return plus original independent validation. Synchronized solver time and upload-through-return have their own columns and paired summaries. At least one cloud dense fixture did not benefit under 3060 Ti 8192 donor costs (minimum ratio 0.969). The grid loss replicated across both hardware and both donor-size contrasts. Fixed-size donor-GPU effects were smaller and heterogeneous. The two 2048 profiles both executed M0, so their timing differences cannot be attributed to routing. The results support a workload-dependent effect of the bundled costs. They do not establish a universal donor GPU preference.

The direction agrees with the primary Stage L full-fit results. The cost-only intervention reproduces the dense versus sparse reversal without changing the convergence prior. At the actual switch, independently monitored adaptive forecasts overestimated dense finishing on the 3090 by +5 to +8 steps and underestimated grid finishing by −267 to −47 steps. The corresponding 3060 Ti ranges were +3 to +11 and −263 to −47. Only forecasts at an executed switch have an observed finishing counterfactual. The cloud rental, host and session differed from those in primary Stage L, so timing comparisons against that historical study are descriptive. Four dense fixtures and two grids are the experimental units. The study is too small for reliable population-level inference.

## Separate fresh grid diagnostic

| Grid | Route | Observed FP64 steps | Solver seconds | Valid seconds |
| --- | --- | ---: | ---: | ---: |
| 48 × 64 development | M0 | 141 | 0.458 | 0.463 |
| 48 × 64 development | F8 | 154 | 0.539 | 0.545 |
| 48 × 64 development | F17 | 144 | 0.511 | 0.516 |
| 48 × 64 development | F25 | 135 | 0.517 | 0.524 |
| 80 × 96 check | M0 | 226 | 0.908 | 0.917 |
| 80 × 96 check | F8 | 365 | 1.479 | 1.488 |
| 80 × 96 check | F17 | 268 | 1.139 | 1.148 |
| 80 × 96 check | F25 | 241 | 1.059 | 1.068 |

All values are measured-call medians. The F17 observed finishing counts were identical within each three-call cell and exceeded 31 by 113 and 237 steps respectively. Both grids satisfy the prespecified positive interpretation of the underestimation hypothesis. F25 reduced the FP64 finish relative to the earlier fixed switches, but incurred more low-precision steps and still lost to M0. On the development grid its shorter finish than F17 did not translate to a faster result. The check grid had the smaller eighth-to-ninth gap and longer convergences, but also changed dimension and spectrum. These two observations cannot identify a gap effect.

The trace figure shows representative measured working-residual trajectories by tracker sample. A change around warm restart can reflect the restart and a change in the residual computation. The proxy forecast uses the working residual vectors at the switch and five samples earlier, the native target and the frozen rho, with a remaining-budget cap. Signed proxy errors (predicted minus observed) for F8/F17/F25 were −110/−89/−76 on the development grid and −322/−217/−187 on the check grid. These are exploratory and separate from the registered 31-step comparison. Working residuals use the iteration operator, including FP32 products during the mixed phase. The adaptive monitor recomputes FP64 residuals independently. These signals and forecasts are not interchangeable.

The fixed-switch routes recorded zero adaptive FP64 monitoring checks. Their measured restart/repair intervals were about 1.15–1.83 ms at the measured medians. Phase totals and working-residual trace collection are included in the timed solver path, and the archive does not isolate the latter's overhead. The adaptive ablation cost coefficients are calibration proxies. Check counts and phase times are observable, but there is no monitoring-off matched control from which to estimate realized per-check overhead here.

## Reproduction and preservation

The read-only audit takes the original deployment bundle and selective checkpoint. Use new output directories. The bundle supplies inputs and the frozen registrations; the checkpoint supplies the original run receipts, environment evidence, traces and exports. The historical bundle stays byte-identical. Its operational supplement hashes are in the provenance and match the two scripts in this repository.

~~~powershell
$P = './.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$Bundle = 'artifacts/stage-l-ablation-deployment/stage-l-cloud-session-v1.tar.gz'
$Checkpoint = 'E:/Research/LOBPCG-archive-v1/stage-l-cloud-session-v1/stage-l-checkpoint.Y3i8l4Yb/checkpoint.tar'
& $P -B -m stage_l_ablation.cloud_audit $Bundle $Checkpoint stage-l-work/audit-reproduction
& $P -B -m stage_l_ablation.combined_analysis stage-l-work/audit-reproduction stage_l_ablation/local-audit stage-l-work/results-reproduction
~~~

The archive SHA-256 is c752f61dd67533645deef281bb810b09c21c4e4b0a7406d800cc7e2ff746a6ff. An independently checksummed C: copy and the verified deployment bundle's E: copy are recorded locally. The original environment receipts remain inside the checkpoint. The publication table retains environment hashes and the relevant pins without installation paths or host identifiers.

[Audit provenance](stage_l_ablation/combined-audit/provenance.json) · [Paired ratios](stage_l_ablation/combined-results/cost-effects.csv) · [Cost figure](stage_l_ablation/combined-results/cost-contrasts.pdf) · [Sparse medians](stage_l_ablation/combined-results/sparse-cells.csv) · [Sparse figure](stage_l_ablation/combined-results/sparse-trajectories.pdf) · [Stage M proposal](STAGE_M_WORKLOAD_AWARE_PROTOCOL.md)
