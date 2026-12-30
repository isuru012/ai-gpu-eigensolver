# Stage K local results

## Result

The independent audit reopened all 36 FP64 eigenpair exports across nine batches, including nine warmups. **All 36 passed** the three absolute accuracy gates, full-rank requirement and native convergence gate. The 8192 evaluation supplied 15 measured calls, three per policy, on one fixed matrix and initialization.

On that fixture, **K beat the strongest fixed policy, F25**, by 14.9% in synchronized solver time and 12.7% in time to a valid result, using medians. The measured valid-solution speedup was 1.145× over F25 and 1.935× over M0. This is an observed within-fixture advantage. It does not establish a hardware-independent advantage or a benefit attributable to AI.

## Performance and accuracy on 8192

| Policy | Solver (s) | Upload–return (s) | Valid solution (s) | Solver speedup vs M0 | Valid speedup vs M0 | Mixed + FP64 steps | Maximum absolute residual across calls | Maximum reserved GPU memory (MiB, includes warmup) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| M0 | 2.676 | 2.733 | 2.938 | 1.000× | 1.000× | 0 + 44 | 7.49e-9 | 542 |
| F17 | 2.070 | 2.127 | 2.336 | 1.293× | 1.258× | 17 + 34 | 2.38e-9 | 798 |
| F25 | 1.476 | 1.533 | 1.739 | 1.813× | 1.690× | 25 + 23 | 3.01e-9 | 798 |
| Size | 2.083 | 2.138 | 2.344 | 1.285× | 1.253× | 17 + 34 | 2.38e-9 | 798 |
| K | 1.256 | 1.312 | 1.519 | 2.131× | 1.935× | 30 + 16 | 2.83e-9 | 800 |

Time to a valid solution adds archived independent CPU validation time to upload-through-return. The IQRs of the three valid-solution times were 7.0 ms for K and 3.0 ms for F25. These repetitions quantify within-batch dispersion only. The independently timed size policy chose the same F17 route and produced identical numerical metrics. The timing differences between those two batches do not isolate a policy effect.

K's median maximum backward error was 1.22e-9 and its median largest principal-angle sine was 1.16e-8. The median absolute eigenvalue error was 2.72e-15 and Frobenius orthogonality error was 1.23e-14. No gate uses backward or subspace error as a threshold. K used about 787.16 MiB median peak allocated and 798 MiB median reserved, both close to F25. The separate warmup-inclusive reserved maximum was 800 MiB.

Qualification at 512 passed, with F17 slower than M0 by valid-solution time (0.192 versus 0.183 s). On the 2048 development fixture F17 improved on M0 (0.354 versus 0.418 s). The 2048 fit and its source SHA-256 were verified against K's evaluation reservation. The 8192 results were not used to refit it.

## What the adaptive policy did

K entered mixed precision on all four calls. It checked at steps 5, 10, 15, 20, 25 and 30. The first check established a comparison point. Its estimated immediate FP64 finishing costs in iterations at the remaining checks were 45, 41, 28, 22 and 20. At step 30 it predicted one step of finishing-work savings from five more mixed steps and rejected that continuation on cost. All four calls finished after 16 FP64 steps. The final online forecast therefore overestimated by four steps, or 25% relative to actual finishing work. Finishing counts at the earlier checkpoints and after a hypothetical extension were not observed. These checkpoints are forecasts, not prediction errors with measured ground truth.

Relative to F25, K did five more mixed steps and seven fewer FP64 steps. Median mixed time increased from 0.182 to 0.342 s, while median FP64 finishing time fell from 1.291 to 0.910 s. Median QR/repair time was about 2.23 ms for K and 1.95 ms for F25. The fitted 2048 monitoring proxy was 1.312 ms/check, about 7.87 ms for six checks **at that calibration cost**. The archive does not isolate GPU monitor time, CPU decision time or synchronization for the 8192 run. The 160 ms difference between mixed phases includes five additional steps and monitoring and cannot be assigned wholly to either. The synchronized solver clocks already charge the in-solver monitoring and finishing work.

## Reproduction

Run in the Windows research checkout with a new output path:

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& .\.venv\Scripts\python.exe -B -m stage_k_local_analysis.audit stage-k-local stage_k_local_analysis/replay
~~~

[Calls and independent metrics](stage_k_local_analysis/data/calls.csv) · [Medians and IQRs](stage_k_local_analysis/data/summary.csv) · [Online forecasts](stage_k_local_analysis/data/forecasts.csv) · [Provenance](stage_k_local_analysis/data/provenance.json) · [Figure PDF](stage_k_local_analysis/data/local-comparison.pdf) · [Figure PNG](stage_k_local_analysis/data/local-comparison.png)

The [RTX 3090 deployment supplement](STAGE_K_RTX3090_FIVE_HOUR_PLAN.md) retains the local model as a direct-transfer comparator and fits the cloud model on a separate development fixture. No local or cloud GPU call was launched for this audit.
