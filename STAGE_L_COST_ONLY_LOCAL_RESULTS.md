# Stage L cost-only ablation — local preliminary results

All 96 RTX 3060 Ti calls independently passed, including 24 warmups and 72 measured calls across 24 sealed batches. The replay checked reservation order, input commitments, model and solver payload hashes, manifests, trace identities and timing arithmetic. It reopened each FP64 export and recomputed the residuals, ordered Ritz errors, Frobenius orthogonality, rank, backward errors and principal-angle sine. Worst absolute residual was 2.2144e-8, about 22.1% of the unchanged 1e-7 limit. Worst eigenvalue and orthogonality errors were 2.269e-15 and 5.188e-14. Maximum backward error was 3.5553e-9 and maximum principal-angle sine was 3.8128e-7.

Every job uses the exact same convergence prior from the frozen RTX 3090/2048 receipt: rho 0.6147580148959619, baseline 40 and F17 finishing prior 31. Only FP64 step time, mixed step time, matrix cast, repair and monitoring proxy differ in the cost vector. The four donors each run all six exact original fixtures.

## Observed local contrast

| Within-session contrast | Dense valid-time speedup | Grid valid-time speedup | Six-fixture speedup |
| --- | ---: | ---: | ---: |
| 8192 vs 2048 costs, 3060 Ti donor | 1.640× | 0.797× | 1.289× |
| 8192 vs 2048 costs, 3090 donor | 1.523× | 0.863× | 1.260× |
| 3090 vs 3060 Ti costs, 2048 donor size | 1.059× | 0.994× | 1.037× |
| 3090 vs 3060 Ti costs, 8192 donor size | 0.984× | 1.076× | 1.014× |

Ratios use the geometric mean of per-fixture ratios of median valid-solution times. Solver-only and upload-through-return clocks are in the linked CSV. Technical repetitions are not independent workloads.

Both 2048 donors chose FP64 for every call. Both 8192 donors chose mixed precision throughout. Their dense switches occurred at step 35, except the 3090 donor on e8192-b, which switched at 30 and finished in 17 FP64 steps. The 3060 Ti donor switched there at 35 and needed 13 FP64 steps. On that input the 3090 donor took 1.299 s solver / 1.598 s valid versus 1.160 / 1.452 s for the 3060 Ti donor. On the larger grid, the 3060 Ti donor switched at 30, followed by 319 FP64 steps, versus 20 plus 279 for the 3090 donor. Their valid times were 1.878 versus 1.587 s, both slower than the FP64-only routes at roughly 1.35 s. At fixed 8192 size the donor-GPU effects differed across fixtures. For example the e8192-a timing ranges also overlapped. No universal donor-GPU winner is supported.

On measured mixed calls with an actual-switch forecast, signed errors (predicted minus observed FP64 steps) were +3 to +11 on dense, median +5 over 24 records, and −263 to −47 on grids, median −140.5 over 12 records. These are technical call counts. The error sign reversal persisted after fixing the prior. There is no observed finishing work for checks at which the policy chose to continue.

The primary experiment showed the same dense benefit and sparse slowdown, with median errors +8 and −139 locally. The cost-only result demonstrates that costs alone can produce a layout-dependent route/performance reversal while the work prior is fixed. It also shows that those costs alone did not remove forecast bias on this prior and these grids. Timing values from the primary run are historical, not paired current-session controls. Even within the ablation the e8192-a FP64-only labels took 3.040 versus 3.374 s valid time on the same execution device and precision path, illustrating timing variability. Different rental CPU validation and transfer behavior will be kept separate in the cross-device report.

[Calls](stage_l_ablation/local-audit/calls.csv) · [Batch medians](stage_l_ablation/local-audit/medians.csv) · [Paired effects](stage_l_ablation/local-audit/paired-aggregate.csv) · [Forecasts](stage_l_ablation/local-audit/forecasts.csv) · [Figure PDF](stage_l_ablation/local-audit/local-paired.pdf)

The exact restore, launch commands, prospective fresh sparse diagnostic and session budget are in the [updated cloud runbook](STAGE_L_COST_ONLY_RUNBOOK.md). No GPU jobs or cloud resources were launched for this audit.
