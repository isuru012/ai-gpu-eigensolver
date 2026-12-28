# Stage L paired RTX 3060 Ti and RTX 3090 results

## Audit and scope

All 512 registered calls passed independent CPU revalidation. Each GPU contributed 16 calibration and 240 evaluation calls across 64 batches. The evaluation comprises 360 measured calls and 120 warmups. The calibration contributes 24 measured calls and eight warmups. Every available export was reopened. The audit checked batch and fixture manifests, exact shared inputs, reservations, regenerated solver bytes, worker receipts, precision traces, timing arithmetic, CUDA build and solver revision. It recomputed all four new calibration fits against their source runs and checked both frozen Stage K model hashes. The two cloud backup copies match the published archive SHA-256. The cloud wheel receipts and driver report were also verified.

The validator recomputed maximum per-column absolute residual, ordered absolute Ritz error, Frobenius orthogonality error, backward error and largest principal-angle sine. The independent acceptance gates were unchanged: 1e-7 residual, 1e-5 eigenvalue error, 1e-8 orthogonality, full rank and native convergence. The worst residual was 2.2144e-8 across both devices, or 22.14% of its limit. Maximum measured archive metrics including warmups were 4.72e-15 eigenvalue error, 5.29e-14 orthogonality error, 3.56e-9 backward error and 3.82e-7 principal-angle sine. There were no numerical, convergence or operational failures among the registered calls.

Archived clocks distinguish synchronized solver time, upload-through-host-return time and time to a valid solution (upload-through-return plus independent validation). CPU replay verifies the arithmetic and retains the original elapsed times. These clocks exclude fixture creation and worker startup. Execution-platform comparisons include differences in the host and software stack. The archived logs do not identify a hardware-only causal effect.

## Paired performance

The table uses the geometric mean of per-fixture ratios of the median of three measured runs. Ratios above one favor the policy relative to M0 on the same execution device.

| Policy | 3060 Ti all | 3060 Ti dense | 3060 Ti sparse | 3090 all | 3090 dense | 3090 sparse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| F17 | 1.105 | 1.235 | 0.884 | 1.056 | 1.152 | 0.886 |
| F25 | 1.200 | 1.452 | 0.819 | 1.111 | 1.290 | 0.823 |
| Size rule | 1.114 | 1.177 | 0.999 | 1.070 | 1.111 | 0.994 |
| Frozen Stage K local | 1.174 | 1.378 | 0.852 | 1.091 | 1.231 | 0.857 |
| Frozen Stage K cloud | 1.237 | 1.526 | 0.813 | 1.172 | 1.360 | 0.871 |
| 3060 Ti fit, 2048 | 0.990 | 0.984 | 1.004 | 0.996 | 0.996 | 0.995 |
| 3060 Ti fit, 8192 | 1.258 | 1.555 | 0.823 | 1.130 | 1.321 | 0.828 |
| 3090 fit, 2048 | 1.006 | 1.007 | 1.003 | 1.001 | 1.006 | 0.992 |
| 3090 fit, 8192 | 1.291 | 1.584 | 0.857 | 1.176 | 1.381 | 0.852 |

The 3090/8192 fit had the best aggregate valid time on each execution platform. On the 3090 it was only about 0.3% ahead of the frozen cloud policy in the aggregate. This comparison does not establish a general ranking. On the two sparse grids even the leading aggregate policy was slower than M0. A policy can pass every numerical gate yet take a poor precision route for performance.

For at-fixed-fixture, fixed-policy timing, using the 3090 instead of the RTX 3060 Ti gave M0 aggregate ratios of 1.487× solver-only, 1.481× upload–return and 1.391× valid-solution. For F25 those were 1.396×, 1.389× and 1.287×. For the new 3090/8192 fit they were 1.383×, 1.376× and 1.267×. The attenuation after validation shows why solver and valid-solution times should be reported separately.

## What the cross distinguishes

- **Calibration GPU at fixed size.** At size 8192, the complete 3090 fit versus the complete 3060 Ti fit gave 1.026× valid-time performance on the 3060 Ti and 1.040× on the 3090. At size 2048 the corresponding ratios were 1.016× and 1.005×. These are whole-fit effects, including timing costs and convergence priors. Small differences between identical FP64 routes also reflect batch timing variation.
- **Calibration size at fixed calibration GPU.** On the 3060 Ti, the 8192 versus 2048 3090-fit comparison was 1.572× for dense and 0.855× for sparse. On the 3090 it was 1.374× for dense and 0.859× for sparse. For 3060 Ti fits on the 3060 Ti, those contrasts were 1.581× and 0.820×. For 3060 Ti fits on the 3090 they were 1.325× and 0.832×. Each size uses one development matrix, so this is the effect of these registered size-specific fits. It cannot isolate calibration size from fixture-specific convergence properties.
- **Interactions.** The ratio of the 8192 and 2048 donor-GPU contrasts was 1.010 on the 3060 Ti and 1.035 on the 3090. Their ratio was 1.025 overall (dense 1.042, sparse 0.990). These descriptive differences-of-log-ratios are small beside the layout reversal. Sparse layout varies together with spectral distribution and problem family, so the layout contrast is not a storage-format-only effect.

The six paired fixtures are the units of analysis; each dense size has two orientations and independent starts, and each sparse size has one grid. Within-batch IQR describes technical variation. Fixture-level ratios, ranges, and leave-one-fixture-out summaries are supplied. No timing repetition is treated as an independent workload. The sparse set cannot support a defensible distributional confidence interval or significance claim for interactions.

## Precision paths, forecast errors and memory

Both executing GPUs returned the same aggregate route counts across 180 measured evaluation calls: 66 FP64-only, 24 F17, 18 F25 and 72 adaptive mixed. Adaptive mixed stopped on cost in 69 calls and on the residual-gap trigger in three. All adaptive mixed calls then used an FP64 finishing phase. The newly fitted 2048 profiles chose FP64 on all fixtures. This is an entry choice; no numerical fallback or memory rejection triggered in the audited evaluation.

The 3090/8192 fit switched after 35 mixed steps on the four dense fixtures and 20 on the two grids, on both platforms. Dense FP64 finishing took 10–14 steps on the 3090 and 11–14 on the 3060 Ti. The two grids needed 117 and 279 finishing steps on each platform. Across cost-triggered measured switches with recorded forecasts, the signed error median was +8 dense and −139 sparse on **each** GPU. Dense errors ranged from +3 to +19 locally and +5 to +19 on the 3090. Sparse errors ranged from −243 to −36 on both. These are errors only where the counterfactual became observable through the actual switch. Forecasts at earlier checks are not measured finishing errors. The agreement of sparse errors across devices is consistent with the same dense-trained work prior failing on slower grid convergence; it does not identify which spectral property is responsible.

Across calibration and evaluation, maximum PyTorch peak reserved memory was 1056 MiB on both devices, with maximum allocated memory of about 1044.4 MiB locally and 1043.5 MiB on the 3090. The CSV retains case-level clocks, memory and iteration counts including warmups. Stage L's calibration probes measure selected operations outside scored calls. Their timings do not identify isolated monitor overhead in the final timings.

## Next experiment

**The registered cost-only ablation is needed to attribute the whole-fit effects.** Both fitted work predictions and measured costs change in the complete-profile cross. Execute the registered ablation without modifying it: four hardware-by-size cost vectors with the 3090/2048 work prior fixed, on both execution GPUs and all six fixtures. This is 24 batches and 96 calls per GPU, **192 calls total**. Reuse the existing M0/F17/F25/size references and the published complete-fit data. The strongest causal contrast within this experiment is a change in switch and valid-solution time when only the cost vector differs. An absence of a layout improvement under this manipulation would point toward a work-prediction limitation rather than prove a specific cause. The anchor is one prior, so interpretation remains conditional on it.

The next fresh development experiment should test the hypothesis that a dense-trained residual contraction prior underestimates FP64 finishing on independently qualified sparse inputs even when the switch point is controlled. Use two new sparse development fixtures, paired identical inputs across GPUs, M0 and forced switches at 10, 20 and 35, with one warmup plus three measured per batch. That is **64 calls** across two GPUs. Record per-pair residual progress and observed finishing work at the forced switch. Reserve new fixtures for any eventual model evaluation. No Stage L evaluation result should be used to fit a revised model. No new execution is authorized by this report.

## Reproduction and tables

Use an unused output directory. The independent replay requires the original Windows Stage L workspace and the two cloud backup TARs. Archive contents are extracted only to temporary storage.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$P='.\.venv\Scripts\python.exe'
$Tar='stage-l-3090-20261228T095902Z.tar'
& $P -B -m stage_l_analysis.combined_audit "E:\Research\LOBPCG-archive-v1\stage-l-cloud3090\$Tar" "C:\Research\LOBPCG-independent-backup-v1\$Tar" E:\Research\LOBPCG-archive-v1\artifacts\stage-l-deployment\stage-l-source-v1.tar.gz stage-l-work stage_l_analysis/replay
& $P -B -m stage_l_analysis.compare stage_l_analysis/replay
~~~

[Audit receipt](stage_l_analysis/combined/combined-verification.json) · [Calls](stage_l_analysis/combined/calls.csv) · [Fixture comparisons](stage_l_analysis/combined/comparison.csv) · [Paired effects](stage_l_analysis/combined/paired-contrasts.csv) · [Aggregates and sensitivity](stage_l_analysis/combined/policy-aggregates.csv) · [Forecast errors](stage_l_analysis/combined/switch-forecast-errors.csv)

Performance [PDF](stage_l_analysis/combined/paired-performance.pdf) · [PNG](stage_l_analysis/combined/paired-performance.png) · Forecasts [PDF](stage_l_analysis/combined/paired-forecasts.pdf) · [PNG](stage_l_analysis/combined/paired-forecasts.png)
