# Stage M implementation and prospective design review

## Question and schedule

Stage L isolated the effect of the cost vector and exposed severe sparse finishing-work underestimation. Stage H thermal1, in contrast, benefited from F25 over M0 (1.629 s versus 1.851 s median valid time). Stage M asks whether workload-aware entry and MP-to-FP64 switching improve valid time on fresh inputs. Thermal1 is motivation only. No thermal1 data or Stage L evaluation, development, or sparse check data are loaded by the fitting path. The sole historical numeric input is the already frozen Stage K-local comparator and its identical hardware cost vector for M. See [Stage H](STAGE_H_RESULTS_AND_DISCUSSION.md) and the [Stage L ablation](STAGE_L_COST_ONLY_COMBINED_RESULTS.md).

This schedule is the prospective implementation of [the Stage M proposal](STAGE_M_WORKLOAD_AWARE_PROTOCOL.md). It moves first execution to the local RTX 3060 Ti. To fit six holdout arms in the fixed 96-slot budget, it removes development F25 and dedicated operation probes. This reduces the development design from 36 to 24 slots and expands holdout from 60 to 72. The inherited frozen cost vector avoids timing new operation probes and preserves the main design contrast. A new RTX 3090 study would require separate approval.

| Split | Independent fixtures | Methods | Calls per cell | Slots |
| --- | ---: | --- | ---: | ---: |
| Development | 4 | M0, F17 | 1 warmup + 2 measured | 24 |
| Holdout | 4 | M0, F17, F25, K, R, M | 1 warmup + 2 measured | 72 |
| Total | 8 | 32 batches | 32 warmups + 64 measured | 96 |

Use a cyclic order by fixture, common starting block and exact same matrix within a block of paired methods. There is one start per fixture. These are four development and four holdout units, with two dense and two structurally different sparse units in each split. Timing repetitions are technical replicates. The order is registered and reproducible, with only limited counterbalancing. Describe thermal drift or other order effects as limitations. RTX 3060 Ti-only results cannot support cross-hardware generalization.

## Matrices and sealing

| Split | Dense | Anisotropic rectangular diffusion | Layered rectangular diffusion |
| --- | --- | --- | --- |
| Development | 2048, 4096 | 41×57 | 59×67 |
| Holdout | 2048, 8192 | 53×73 | 71×83 |

Dense matrices use the controlled Hadamard basis construction from Stage K with new seeded permutations and seeded positive affine transformations of the spectrum. The operator is (Q(alpha D+eta I)Q^mathsf{T}), with (alphain[0.8,1.2)) and (etain[0.02,0.08)). The sparse matrices are Dirichlet weighted-diffusion Kronecker sums of two SPD tridiagonals; each tridiagonal has diagonal (w_i+w_{i+1}) and off-diagonal (-w_{i+1}) with positive conductances. Anisotropic conductances are constant per axis with strongly unequal strengths. Layered conductances have four seeded regions per axis, producing coefficient jumps and a different spectrum. The latter represents a separable thermal-diffusion surrogate. It does not reproduce the industrial thermal1 matrix.

Sparse references use pairwise sums and tensor products of independently diagonalized one-dimensional operators. Dense references use the constructed spectrum and basis. The minimum accepted eighth-to-ninth gap is 1e-10 with reference residual < gap/100. CPU qualification independently checks residual ≤1e-9 and Frobenius orthogonality ≤1e-10. Matrix and starting-block seeds are separate, listed with exact fixture metadata in the setup code. Shape, conductances, seeds, spectral norm, gap, starting block, and reference are content-addressed.

Preparation emits a development fixture set, a private holdout tar and a design receipt binding every fixture and the tar. The fit reads only development reservations and results. The runner must seal and verify every development slot, write the development-derived policy and bind all development manifests before it can extract holdout files. This is a hash-bound procedural seal for the local experiment. Keep the tar private and do not inspect it or its metrics during fitting. It is not an access boundary against the researcher who owns the files. The launcher creates the execution registration only when the researcher manually requests Run. An offline preparation attempt is not evidence of a GPU execution.

## Controls and attribution

- **M0** is FP64. **F17** and **F25** use their historically registered mixed-product switch and the same warm restart.
- **K** uses the exact frozen K-local parameters and existing Stage L K implementation.
- **R** uses a fixed routing table derived from fresh development only. Within each of dense, anisotropic and layered families, route to F17 only if both measured F17 calls validate, switch at 17, and their worst valid time is less than the best M0 valid time on every development fixture of that family. Otherwise route to M0. Treat invalid or incomplete development cells conservatively. This simple rule charges conversion and restart via measured valid time. It uses no holdout knowledge.
- **M** uses R's exact entry gate and memory fallback. For mixed routes it keeps K's five-step FP64 residual recomputation, discrepancy and native/reserve gates. Its per-column log contraction uses only consecutive FP64 residual norms. It caps the contraction by a historical rho slowed down when the family's maximum observed F17 finish exceeds the historical finish. Nondecreasing residuals below the target need no extra work, and nondecreasing residuals above it get the remaining budget. Continue mixed only if predicted saved FP64 work pays the next five mixed steps and monitor proxy. Warm restart and final FP64 validity are unchanged.

R versus F17 measures the effect of choosing entry by workload relative to always entering mixed precision. M versus R holds entry fixed and measures the net effect of dynamic switching and its overhead together. K versus M is a comparison of complete policies, since K may enter mixed on a different workload. Compare K/M forecast errors only at actual switches with an available same-step forecast, and identify matched checkpoint observations separately. A skipped check, a switch before a second monitor point, and a forecast on a continue decision have no observed target for the counterfactual finish. The mixed working residual trace never substitutes for a recomputed FP64 forecast. If R and M both choose FP64 on all holdouts, the dynamic comparison is unexercised and therefore inconclusive.

Synchronized solver timing includes conversion, monitoring, prediction, warm restart, FP64 finishing, and any policy routing within a solve. The reporting payload also captures working norms and records them in the timed path, consistently with the inherited K harness. Candidate-independent preparation, compilation and the memory-based route resolution happen before timed calls. Upload-through-host-return includes moves in and out. Valid time adds independent CPU validation. There is no extra recovery solve after a numerical failure. A memory-ineligible adaptive policy selects M0 before timing and records that route, while memory-ineligible fixed controls fail the resource gate. The fixed controls make no adaptive FP64 monitoring checks. Independent accuracy uses the unchanged 1e-7 maximum absolute residual, 1e-5 maximum absolute eigenvalue error and 1e-8 Frobenius orthogonality gates, plus native convergence and a defined subspace diagnostic. Backward error and subspace sine remain descriptive. Precision is FP64 state, FP32 products only on mixed routes, and FP64 finishing, with TF32 disabled. Request eight smallest eigenpairs, width 13, 900 steps, native tolerance 5e-9.

## Interpretation before seeing results

Use measured-call medians and ranges on each fixture. Report numerical and native failure, infrastructure failure, NOT_RUN, actual solver route, switch and trigger, observed finishing iterations, same-switch forecast error, three timing clocks, and peak memory. Compute paired ratios only where both measured calls in each method are valid. Report each per-fixture sign before aggregating any group.

Positive evidence for dynamic switching requires complete valid coverage and an M valid-time advantage over R on at least two independent holdout fixtures with actual mixed entry, with no material regression on the other complete holdouts and no material regression against the best deterministic fixed control. A material timing change means the paired median difference exceeds the larger of the two within-cell measured ranges and 5% of the faster median. Five percent is a prospective engineering margin, not a significance threshold. Better forecasts with slower valid solutions do not satisfy the hypothesis. A negative result is consistent failure to beat R or losses against R beyond this margin despite exercised dynamic routes. Contradictory fixture signs, missing comparisons, overlapping ranges or unexercised routes are inconclusive. Treat the routing effect separately, using the same timing margin. No universal sparse performance claim follows from these fixtures.

## Manual Windows execution

Offline planning and CPU input qualification are separate from GPU execution. Estimated peak GPU capacity gate is 2.78 GiB, with 5.56 GiB host availability and 2 GiB additional run disk needed after the fixtures are in place. Allow 15–30 minutes for local execution and verification as a planning range, within a 45-minute launcher window. This adds margin to earlier Stage L timings for 32 short batches, fresh workload spectra and CPU validation. The worker has a 600-second timeout per batch. Actual timing remains unknown. The launcher checks live device, VRAM and host memory before execution.

~~~powershell
# From the repository, CPU-only verification of the prepared inputs and schedule.
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_m/Start-StageM.ps1 -Stage Plan

# Start or resume only when ready to run the GPU experiment.
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_m/Start-StageM.ps1 -Stage Run -Minutes 45
~~~

Pause at a batch boundary by creating `stage-m-work/prepared-v2/PAUSE` from another PowerShell window. After the launcher exits, copy the complete workspace to a new backup directory and compare SHA-256 file inventories. Reuse the same absolute workspace path for restoration. Archive PAUSE before resuming. A worker error stops the controller after it seals the available slots and preserves its log. Do not resume until the error is understood. Reconciliation is only for an open reservation. Confirm the recorded worker and any descendants are gone before using it. Calls with full receipts are validated. Missing calls are recorded as NOT_RUN and are not repeated.

~~~powershell
$Root = 'stage-m-work/prepared-v2'
# Pause from a separate PowerShell terminal.
New-Item -ItemType File -Path "$Root/PAUSE"
# After stopping, preserve the marker before resuming.
if (Test-Path "$Root/PAUSE") { Rename-Item "$Root/PAUSE" ('pause-' + [guid]::NewGuid().ToString('N')) }
# Only for an interrupted reservation with the worker tree confirmed stopped:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_m/Start-StageM.ps1 -Stage Reconcile -WorkerStopped
# After all slots seal:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_m/Start-StageM.ps1 -Stage Verify
& './.venv/Scripts/python.exe' -B -m stage_m.export $Root "$Root/calls.csv"
~~~

The CSV is a compact per-call view, including failures. Use the sealed batches for original per-eigenpair residual vectors, adaptive forecast history, process receipts and timing provenance. No historical solver or protocol source was altered.
