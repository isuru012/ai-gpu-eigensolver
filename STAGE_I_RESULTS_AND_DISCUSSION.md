# Stage I calibration and prediction results

## Archive and numerical audit

All eight terminal batch manifests and 32 FP64 exports verified. There were eight instrumented warmups and 24 ordinary measured solves. All passed. Recomputed absolute residual, eigenvalue error, Frobenius orthogonality defect, backward error and principal angles from the prepared operators and reference bases. The worst values were 7.3481e−8, 6.8212e−13, 7.3151e−14, 4.8988e−9 and 3.8638e−7, respectively. Gates on the first three remain 1e−7, 1e−5 and 1e−8. All native and rank gates passed. Four diagnostic sparse calls recorded warnings. The 24 measured calls recorded none.

Reverified reservation hashes, solver payloads, worker tasks, software identity, runtime before/after receipts and all validator pins. Reverified the full protected runtime inventory. Stage I continuation hash cd4d18baec923bbe05a3c09b114e0bb906c9c05d98d4f98c7334e898b71e85bd. The original v1 partial archive and its exact hashes remain linked to the continuation. The replay was read-only against the research archives. The 180 operation samples were checked for expected shapes, keys, finite clocks and allocation consistency. An archive audit cannot independently recreate physical timing.

## Diagnostic operation medians

Each entry is synchronized wall milliseconds per operation, median of three timed bursts. Bursts were warmed and performed only inside excluded diagnostic calls. The CSV also reports CUDA-event elapsed intervals and widths 8 and 39. An event interval covers stream elapsed time, which can include idle time. It is not the sum of individual GPU kernel execution times.

| Workload | FP64 width 13 | FP32 width 13 | FP32 plus casts | Matrix cast | Device monitor | Monitor plus host scalar | Idle sync | QR plus rank proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion 2048 | 1.253 | 0.099 | 0.108 | 0.159 | 1.304 | 1.360 | 0.0066 | 1.992 |
| Fashion 8192 | 19.682 | 0.721 | 0.763 | 1.964 | 19.727 | 19.885 | 0.0073 | 2.139 |
| Grid 48×60 | 0.128 | 0.128 | 0.167 | 0.060 | 0.252 | 0.268 | 0.0065 | 1.675 |
| thermal1 | 0.753 | 0.278 | 0.343 | 0.090 | 0.663 | 0.701 | 0.0067 | 5.789 |

Width-13 FP32 plus casts cost about 10.1%, 5.8%, 30.2% and 23.3% more than FP32 products alone, in table order. On the grid, the combined result was about 30% slower than the FP64 product. On Fashion 8192 it was roughly 26 times faster at this width. Whole-solver differences are smaller because product timings omit state updates, large and varying trial widths, stopping, synchronization, restart and validation.

The host monitor adds about 0.056, 0.158, 0.016 and 0.038 ms over the device-result burst. This subtraction compares separate bursts with different synchronization schedules. It includes scheduling and launch effects and does not isolate device-to-host latency. The idle synchronization cost was about 6.5–7.3 microseconds. An accurate monitor at 8192 costs about 20 ms under this probe, largely consistent with doing a full FP64 operator product. Its exact cost and frequency inside M3d remain unmeasured here. The QR proxy is on the initial block. The archived actual repair span is reported below.

The second operator raised allocated memory by 16, 256, 0.271 and 11.234 MiB. Warmup allocator peaks were 59.1, 785.5, 14.1 and 187.5 MiB, respectively. Max reserved memory for these diagnostics was 72, 796, 28 and 314 MiB. Sparse storage includes COO metadata, so the incremental allocation exceeds the cost of values alone. These are allocator observations and omit allocations outside PyTorch.

## Scored solve evidence

Medians of three uninstrumented measured calls per cell. Phase medians are computed independently. Upload and validation data are retained per call.

| Workload | M0 FP64 steps | F25 mixed + FP64 | M0 solver ms | F25 solver ms | F25 mixed / repair / finishing ms | F25 valid-time speedup |
|---|---:|---:|---:|---:|---:|---:|
| Fashion 2048 | 11 | 25 + 3 | 89.82 | 159.42 | 129.87 / 1.73 / 27.00 | 0.60× |
| Fashion 8192 | 12 | 25 + 3 | 675.19 | 365.40 | 186.77 / 1.82 / 176.04 | 1.63× |
| Grid 48×60 | 139 | 25 + 118 | 571.39 | 598.52 | 109.25 / 1.36 / 487.14 | 0.96× |
| thermal1 | 133 | 25 + 93 | 1803.26 | 1570.31 | 344.24 / 5.54 / 1218.60 | 1.14× |

Stage H gave the same F25/M0 ordering on these four inputs. The Fashion 2048 comparison here uses ordinary campaign CPU validation for both arms, while Stage H M0 had recovery CPU timing. Stage I shows that cheaper products are insufficient where finishing work is already short. The sparse cases disprove a single layout-based inference. The grid sees little product gain and little iteration gain. Thermal benefits from both cheaper products and fewer iterations, with the latter directly counted. Differences between width-13 probe gains and full step costs cannot be attributed to particular kernels without further traces.

## Predicting without future finishing counts

This is a developmental replay on existing workloads. For each case, exclude its entire family from predictor fitting. Fit a same-layout prior for step counts and FP64 contraction on other Stage H families, and use held-case Stage I operation probes as hardware inputs. Prior work and phase timing are taken from other families. The two Fashion cases train on the small controlled dense case. Each sparse case trains on the other sparse case. This is deliberately simple and has weak coverage. It also needs measured operator profiles, so the replay is conditional on profile availability or a charged calibration. A lower bound from two width-13 products does not represent the actual trial variation.

Select the starting route by pricing baseline and mixed priors. At step 17, estimate remaining FP64 work from the maximum **already observed** accurate residual, a training contraction and a target of norm times native tolerance. Extrapolate the residual from steps 10 and 17 for eight more mixed steps, guarding at an FP32 scale floor and cutting off growth. Switch at 17 unless the predicted saving repays eight mixed steps and a monitor. Compute a separate estimate at 25 using information available *at 25*. Actual Stage H finishing counts and performance enter comparisons only after forecasts.

| Workload | Initial route | Observed best | Predicted / observed finish at 17 | Predicted from 17 / observed finish at 25 | Continue at 17? |
|---|---|---|---:|---:|---|
| Fashion 2048 | M0 | M0 | 5 / 3 | 5 / 3 | No |
| Fashion 8192 | F17 | F17 | 7 / 3 | 7 / 3 | No |
| Grid | F25 | M0 | 118 / 125 | 113 / 118 | No |
| thermal1 | M0 | F25 | 118 / 107 | 109 / 93 | Yes |

The starting model got 2/4 best routes versus 3/4 for the size rule. It overestimated the grid benefit and failed to route thermal1 into mixed precision, so its correct thermal1 continuation is a conditional counterfactual. Mean absolute finishing errors were 6.0 at step 17 and 6.75 when forecasting step-25 finishing from step 17. Attempting to predict from the actually observed step-25 residual gave 7.75 steps MAE. This points to a contraction and restart-state model error, beyond estimating the next residual alone. The continuation directions matched the four archived F17/F25 orderings on these inputs. Only one case favored continuing. No prediction statistic here establishes performance on unseen families. A true cost test must run the trusted rule, charge sampling and monitor costs and score fresh inputs.

The candidate Stage J rule uses per-column work estimates, measured phase costs and a charged monitor. The offline replay uses the block maximum as a simple diagnostic. Resident plan selection, heterogeneous Ritz convergence and gap-induced nongeometric progress remain open. Require validation on every configuration and disclose fallbacks.

~~~powershell
.\.venv\Scripts\python.exe -B -m stage_i_results.audit
.\.venv\Scripts\python.exe -B -m stage_i_results.predict
.\.venv\Scripts\python.exe -B -m stage_i_results.figures
~~~

[Original recovery](STAGE_I_STARTUP_RECOVERY.md) · [Operation samples](stage_i_results/operations.csv) · [All calls](stage_i_results/calls.csv) · [Prediction errors](stage_i_results/predictions.csv) · [Vector PDF](stage_i_results/stage-i.pdf) · [360 dpi PNG](stage_i_results/stage-i.png)
