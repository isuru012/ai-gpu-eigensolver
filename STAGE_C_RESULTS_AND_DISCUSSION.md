# Stage C results and dissertation discussion

F17 and M3d both retained a valid-solution advantage in the fresh confirmation inputs when averaged over both sizes. Each method passed 48/48 measured solves. F17 had lower median valid time than M3d in 15/16 cells. Five F17/M3d within-batch timing ranges overlap. These are nested GPU repeats with two initial blocks per spectrum and the same orientation throughout confirmation. Counts and ranges are descriptive.

| Dimension | Method | Solver speedup | Upload through return speedup | Valid-solution speedup |
|---|---|---:|---:|---:|
| Both | F17 | 1.5068× | 1.4805× | 1.4459× |
| Both | M3d | 1.3269× | 1.3080× | 1.2830× |
| 2048 | F17 | 1.1902× | 1.1821× | 1.1711× |
| 2048 | M3d | 1.0065× | 1.0046× | 0.9988× |
| 4096 | F17 | 1.9076× | 1.8543× | 1.7850× |
| 4096 | M3d | 1.7493× | 1.7029× | 1.6481× |

Valid time is upload through host return plus measured independent FP64 CPU validation. Solver includes synchronization, repair and telemetry. Protected startup, staging and fixture generation are separate. Report all three clocks because absolute savings diminish when fixed and host-side costs are included.

## What changed between screening and confirmation?

Stage S used seed/orientation pairs (181,327) and (182,328), included 512, and crossed both gaps only at 4096. Its aggregate equally weighted dimensions after within-size aggregation. Stage C used seeds 173/174 with one new shared orientation 318, crossed both gaps at both sizes, and equally weighted 16 cells. It is a fresh draw within the same matrix family. F25 was excluded by design. Confirmation does not directly replicate the post hoc F17/F25 reversal.

A like-for-like comparison uses wide/wide only. At 2048, S→C valid speedups are F17 1.247→1.089 and M3d 1.156→1.006. At 4096, F17 2.045→1.830 and M3d 1.898→1.654. At 4096 with all four spectra, F17 1.882→1.785 and M3d 1.751→1.648. Excluding 512 and broadening 2048 coverage changes the aggregates. The wide/wide comparison still differs in random inputs and execution session, so it cannot isolate an orientation, seed or hardware effect.

## Why M3d breaks even at 2048

At both sizes M3d switched at step 20 in sixteen calls and step 30 in sixteen, including warmups. The median of measured-cell medians is 25 mixed steps, 2.5 accurate checks and 5.5 finishing steps at both sizes. M0's analogous median was 23.5 FP64 iterations at both. M3d's mixed phase medians were 153 ms at 2048 and 148 ms at 4096, with QR repair about 2 ms. Its finishing phase medians were 49 ms and 102 ms. Meanwhile M0's solver medians grew from 200 to 429 ms. The same method pays similar mixed costs while displacing substantially more FP64 wall time at 4096. Separate stage medians need not sum to the solver median. Larger dense matrix–block products and amortization of monitoring overhead are consistent explanations. There is no operation trace here that attributes savings to specific kernels.

M3d's per-cell valid speedup ranged 0.885–1.105 at 2048 and 1.496–1.832 at 4096. The median relative within-batch timing ranges for M0/F17/M3d were 3.45%/8.48%/6.04% at 2048 and 1.70%/4.29%/6.39% at 4096. The 2048 aggregate M3d effect is much smaller than this dispersion. Treat it as break-even on these inputs.

## Scientific contribution

The dissertation can report independent confirmation of mixed-precision warm-restart performance at 4096 under the frozen gates and show where monitoring fails to repay its cost. All calls passed, so the data do not demonstrate a reliability advantage of monitoring. The measured trade-off between mixed progress and finishing work motivates an explicitly prospective separation study. The [Stage S matrix construction](SPECTRAL_GAP_SWITCHING_INVESTIGATION.md) moved 4,082 unwanted eigenvalues when changing the 13–14 gap. The [targeted Stage G design](STAGE_G_TARGETED_PROTOCOL.md) compares moving λ13 alone, moving the two local endpoints at fixed gap, and changing only tail density. A transferable estimate of the marginal value of mixed work would be a substantive extension if it beats fixed and residual-only switching after accounting for its own cost. [Cluster-robust block convergence](https://arxiv.org/pdf/2211.01499) motivates the spectral contrasts. [Mixed precision LOBPCG](https://arxiv.org/pdf/2302.12528) supplies precedent for the general approach. Neither supplies a calibrated switch for this setting.

[Publication figure PDF](stage_c_results/confirmation.pdf) · [360 dpi PNG](stage_c_results/confirmation.png) · [Complete audit](STAGE_C_INDEPENDENT_AUDIT.md)
