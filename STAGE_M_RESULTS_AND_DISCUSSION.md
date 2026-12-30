# Stage M results and discussion

## Summary

Stage M passed independent numerical validation for all 96 calls. The dynamic policy M was 1.607× faster than the matched routing control R on the 8192 dense fixture, but there was no material advantage on the smaller dense fixture. Both policies chose FP64 on both sparse holdouts. **The primary dynamic-adaptation result is inconclusive under the registered rule**, which requires a material advantage on at least two independent mixed-entry holdout fixtures. Workload routing did prevent the sparse slowdowns that occurred with frozen K. The new forecast did not show better accuracy: M predicted 860 steps at the large dense switch, and only 12 were needed.

## Audit and independence

The read-only audit rehashed the original design, K-local model, 32 reservations and batch manifests, process and exit receipts, regenerated all solver payloads, and independently recalculated FP64 residual vectors, eigenvalue errors, orthogonality, backward error and principal-angle sine from 96 eigenpair exports. It checked original timing arithmetic and allocator counters, and confirmed the analytic reference residuals, fixture manifests, distinct matrix and starting seeds, and byte-identical extraction of the committed holdout archive.

| Split | Batches | Warmups | Measured | Valid | Invalid | Nonconverged | Infrastructure failure | NOT_RUN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 8 | 8 | 16 | 24 | 0 | 0 | 0 | 0 |
| Holdout | 24 | 24 | 48 | 72 | 0 | 0 | 0 | 0 |

The development-only routing table reproduced exactly from the eight development manifests. The stored freeze bound those hashes, the original design, and the fit. The development seals preceded the freeze, and holdout worker receipts followed it. Every holdout reservation used the same reconstructed fit. This verifies no holdout input in the recorded fit and selection path. The local seal is procedural; filesystem times and the archived provenance cannot establish whether somebody independently viewed the tar outside that path.

The held-out fixture archive remains local, SHA-256 `5c1823f44a33c9e52d8b1baf90e8b6efe8f7a7cc696e43175810197137c180e4`. The execution used RTX 3060 Ti and PyTorch 2.11.0+cu126 at revision `70d99e998b4955e0049d13a98d77ae1b14db1f45`. The frozen native tolerance was 5e-9, with 900 steps maximum, eight smallest eigenpairs and width 13. Worst results over all calls were:

| Diagnostic | Maximum | Frozen gate |
| --- | ---: | ---: |
| Absolute residual | 1.574e-8 | 1e-7 |
| Absolute eigenvalue error | 5.107e-15 | 1e-5 |
| Frobenius orthogonality error | 5.011e-14 | 1e-8 |
| Backward error | 3.596e-9 | Descriptive |
| Largest principal-angle sine | 3.861e-7 | Defined diagnostic required |

Peak PyTorch allocator usage was 825,400,320 bytes allocated and 836,763,648 bytes reserved (787.16 and 798.00 MiB). These figures exclude non-allocator device memory. Per-cell maxima are in the results CSV. No experimental records or acceptance thresholds were changed.

## Holdout performance

Each entry is a median of two measured calls in seconds. The three times are synchronized solver / upload-through-host-return / time to a valid solution. The last includes the original independent CPU validation time. The audit's CPU replay time never enters this metric. The fixture is the unit of analysis. The two timing repetitions only describe technical dispersion.

| Fixture | M0 | F17 | F25 | K | R | M |
| --- | --- | --- | --- | --- | --- | --- |
| Dense 2048 | .355/.360/.384 | .327/.331/.355 | .296/.302/.326 | .292/.296/.320 | .318/.321/.346 | .322/.327/.354 |
| Dense 8192 | 2.633/2.691/2.930 | 2.085/2.148/2.384 | 1.469/1.528/1.766 | 1.121/1.179/1.418 | 1.989/2.048/2.287 | 1.123/1.184/1.423 |
| Anisotropic 53×73 | .775/.776/.787 | .922/.923/.935 | .838/.839/.851 | .896/.897/.908 | .781/.782/.794 | .781/.782/.795 |
| Layered 71×83 | 1.410/1.412/1.423 | 1.745/1.747/1.759 | 1.773/1.774/1.787 | 1.916/1.917/1.930 | 1.434/1.435/1.448 | 1.415/1.416/1.428 |

Measured mixed steps / FP64 finishing steps:

| Fixture | M0 | F17 | F25 | K | R | M |
| --- | --- | --- | --- | --- | --- | --- |
| Dense 2048 | 0/44 | 17/29 | 25/19 | 30/16 | 17/29 | 35/13 |
| Dense 8192 | 0/43 | 17/32 | 25/22 | 35/12 | 17/32 | 35/12 |
| Anisotropic | 0/181 | 17/193 | 25/165 | 15/191 | 0/181 | 0/181 |
| Layered | 0/311 | 17/363 | 25/363 | 15/404 | 0/311 | 0/311 |

### Dynamic continuation versus routing

The registered materiality margin is the maximum of the two within-cell timing ranges and 5% of the faster median. M versus R saved 0.864 s on dense 8192, well above the 0.071 s margin. It took 18 more mixed steps and 20 fewer FP64 finishing steps. Measured median phase times for R were about 0.130 s mixed, 0.002 s repair, and 1.856 s finishing. For M they were about 0.404 s, 0.002 s, and 0.715 s. These component medians are descriptive and need not sum to the median solver time. The finish was shorter enough to repay the higher mixed-phase cost, including monitoring. K made the same switch, finished in the same number of steps, and differed from M by only about 5 ms in median valid time. Stage M's forecast change therefore offered no material benefit over K on this fixture.

On dense 2048, M extended the mixed phase from 17 to 35 steps and eliminated 16 FP64 finishing steps versus R, but median valid time increased 8 ms. This is within the registered margin of 58 ms, with a roughly 55 ms spread in M solver time. Neither a material win nor a material loss is supported. M switched on the discrepancy gate here, so there is no M cost forecast at the actual switch. No earlier continue decision has an observed same-checkpoint finishing target.

On both sparse fixtures M and R took the same FP64 route and did not exercise dynamic monitoring. Relative to F17, static R saved 1.178× on anisotropic and 1.215× on layered diffusion. M and R did not materially differ from M0 on either. Frozen K was adversely slower than M0 on both sparse fixtures, with valid-time speedups relative to M0 of 0.866× and 0.738×. K's estimates at the switch underpredicted finishing by 131 and 345 steps. F25 on anisotropic reduced finishing below M0's iteration count, yet the mixed phase and restart made the solve slower. Layered diffusion penalized both fixed switches and K more strongly. This supports fresh-workload-specific entry rather than a universal sparse rule. The layered surrogate does not reproduce the earlier thermal1 benefit, which remains direct evidence that some sparse problems do benefit from mixed precision.

Thus Stage M addresses the observed dense–sparse reversal **for these holdouts through its entry gate**, demonstrated by R. The results are positive for routing on both sparse fixtures; adverse for K's sparse choice; inconclusive for the primary dynamic-adaptation claim; and negative for the specific claim that M improved the large-dense finishing forecast. There is no overall negative result for valid-time adaptation because the dense 8192 improvement is material. None of these comparisons establishes a population effect.

### Forecast mechanics and overhead

On dense 8192, K predicted 28 finishing steps at step 35. M predicted the cap of 860 and also switched at 35. Both observed 12, giving signed errors of +16 and +848. Several independently recomputed FP64 residual norms increased between mixed steps 30 and 35. M's per-column conservative extrapolation treats a noncontracting above-target column as needing the remaining budget. This capped both its current and next-check estimates and predicted no savings from continuing. A flat or increasing residual during the mixed phase can indicate a precision floor or temporary nonmonotonic progress; neither implies an equally slow FP64 warm restart. The observed cap is evidence against using that extrapolation as a calibrated remaining-work prediction. It does not establish the mechanism of the plateau on these inputs. On dense 2048 K's actual switch forecast was exact (16), while M's discrepancy-triggered switch supplies no matched forecast-error observation.

The FP64 checkpoints are computed independently with the full-precision operator and Ritz residuals. They are not working residual proxies. K/M recorded six or seven checks on dense, and K recorded three checks on each sparse fixture; R recorded none. Monitoring and prediction are included in the mixed interval, which also includes mixed steps and associated synchronization. The archive has no isolated monitor or prediction timer and no matched monitoring-off control at the same switch. The extra mixed-phase time cannot be assigned causally to monitoring. Repair is separately observable as a synchronized phase interval, but it includes restart work around QR. The guard-rejected, FP64-only routes have no mixed-phase or monitoring cost. No new profiling was used in this analysis.

## Reproduction

Run the audit and analysis into fresh directories. The original workspace must retain its registered absolute path. The audit requires read access to the local raw evidence and performs no GPU work.

~~~powershell
$P = './.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $P -B -m stage_m.audit stage-m-work/prepared-v2 stage-m-work/audit-reproduction
& $P -B -m stage_m.analyze stage-m-work/audit-reproduction stage-m-work/results-reproduction
~~~

[Audit provenance](stage_m/audit-v1/provenance.json) · [Call table](stage_m/audit-v1/calls.csv) · [All 24 holdout cells](stage_m/results-v1/holdout-cells.csv) · [Paired effects](stage_m/results-v1/paired-effects.csv) · [Valid-time figure](stage_m/results-v1/holdout-valid-times.pdf) · [FP64 forecast figure](stage_m/results-v1/dense-forecast.pdf) · [Stage N proposal](STAGE_N_EQUAL_BUDGET_PROTOCOL.md)
