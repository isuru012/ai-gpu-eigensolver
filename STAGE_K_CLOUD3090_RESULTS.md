# Stage K RTX 3090 results and discussion

## Main result

On the byte-matched 8192 fixture, recalibration changed the predicted finishing counts but left the precision path identical. On the fresh 16384 fixture, K-cloud switched at step 30 and finished in 14 FP64 iterations. K-local switched at step 10 and needed 32 FP64 iterations. K-cloud was 31.4% faster by median time to a valid solution than K-local, and 5.6% faster than F25, the strongest fixed control. These are measured contrasts on two particular fixtures. They do not establish a general advantage for recalibration.

## Archive and numerical verification

Archive SHA-256: 9a98f17fe2b8de0b24e7d54fa5014495f55373bded01be9ba94f0b613262d61e. The replay checks each batch manifest, fixture manifest, reservation, source receipt and solver export, and recomputes the gate decisions on the CPU. It sorts Ritz values consistently, computes per-pair FP64 residuals and normalized backward errors, compares against the stored reference eigenvalues, checks rank and Frobenius orthogonality, and computes the maximum principal-angle sine independently using SciPy. No GPU calls were rerun.

All 80 exports passed, including 60 measured and 20 warmup calls, across 20 batches. The gates were residual ≤1e-7, maximum eigenvalue error ≤1e-5, Frobenius orthogonality ≤1e-8, full rank and native convergence of at least the requested number of columns. Backward error and angle remain diagnostics. The largest absolute residual was about 8.25e-9, approximately 8.25% of the residual limit. There were no numerical failures or missing calls in the final backup. The largest eigenvalue error was 3.386e-15 and the largest orthogonality error was 2.387e-14. The maximum backward error was 3.570e-9 and the maximum principal-angle sine was 4.748e-8.

The 8192 cloud and RTX 3060 Ti matched input directories are byte-identical, including matrix, initial block, reference, metadata and manifest. The copied local cost model also matches exactly. The replay reconstructs every dense operator and analytic target basis from its registered spectrum and orientation. On the 16384 fixture, Windows reproduced the seeded starting block except for a single one-ULP difference (4.44e-16), consistent with cross-platform normal generation. The reseeded block is a diagnostic check. The archived starting block remained the input for every comparison. The 16384 qualification and evaluation use the same fixture and should not be treated as independent inputs.

## Performance

Times below are medians of three measured calls. Solver time is synchronized; upload–return includes transfer in both directions. Valid time adds the original independent CPU validation. It excludes reference preparation and process startup. The CPU replay preserves the original clocks.

| Fixture / policy | Solver (s) | Upload–return (s) | Valid (s) | Valid speedup vs M0 |
| --- | ---: | ---: | ---: | ---: |
| 8192 M0 | 1.403 | 1.437 | 1.763 | 1.000× |
| 8192 F17 | 1.133 | 1.169 | 1.494 | 1.180× |
| 8192 F25 | 0.825 | 0.858 | 1.190 | 1.482× |
| 8192 size | 1.171 | 1.220 | 1.635 | 1.079× |
| 8192 K-local | 0.726 | 0.766 | 1.173 | 1.503× |
| 8192 K-cloud | 0.725 | 0.765 | 1.175 | 1.501× |
| 16384 M0 | 4.586 | 4.760 | 6.182 | 1.000× |
| 16384 F17 | 2.934 | 3.066 | 4.504 | 1.373× |
| 16384 F25 | 2.150 | 2.346 | 4.034 | 1.532× |
| 16384 size | 2.963 | 3.187 | 4.847 | 1.275× |
| 16384 K-local | 3.692 | 3.868 | 5.549 | 1.114× |
| 16384 K-cloud | 1.974 | 2.153 | 3.809 | 1.623× |

On matched 8192, the 3090 was 1.91× faster in solver time and 1.67× faster in valid time for M0, and 1.73× and 1.29× faster for K-local respectively. K-local took 30 mixed and 17 FP64 iterations on the 3090 versus 30 and 16 locally, despite exact input identity. Different numerical backends or rounding trajectories can explain this, but no operation-level trace identifies the cause. The cloud CPU validation time was also higher in these measurements. In particular, the size rule independently ran the same F17 route, and their timing difference illustrates why batch timing and host validation matter.

### Precision paths and forecasts

| Fixture / policy | Mixed steps | FP64 steps | Final forecast | Forecast error | Checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8192 K-local | 30 | 17 | 20 | +3 | 6 |
| 8192 K-cloud | 30 | 17 | 18 | +1 | 6 |
| 16384 K-local | 10 | 32 | 55 | +23 | 2 |
| 16384 K-cloud | 30 | 14 | 24 | +10 | 6 |

The model overpredicted finishing work at all observed switches. Earlier forecasts and the projected “continue” counts are counterfactual. No alternate finishing path was executed at those same checkpoints. On 16384 both models predicted a two-step saving at step 10. The unchanged local costs valued that saving at about 17.7 ms against 26.5 ms for the additional mixed block and monitoring proxy. Cloud calibration valued it at 64.7 ms against 37.7 ms. That flips the registered cost decision. The cloud model is still biased on that case despite its better observed timing.

K-cloud's near-identical 8192 solver timing did not translate into a valid-time benefit over K-local. On 16384 its solver time was 8.2% below F25, with a 5.6% valid-time reduction. This is a single separately timed batch per policy on one input. The development monitor estimate was 9.97 ms/check on the 3090 versus 1.31 ms/check in the local 2048 fit. Those proxies come from different sizes and hosts. The archived solver clocks include monitoring, conversion, repair and finishing. They do not isolate monitoring at 16384.

### Memory and scalability

At 8192 the largest reserved peaks were 542 MiB for M0 and 798 MiB for the mixed routes. At 16384 they were 2,112 MiB for M0 and about 3,136–3,138 MiB for mixed routes. These are PyTorch reserved allocations; they exclude other processes and driver allocations. Individual peaks and residual diagnostics are in the call table.

Qualification M0 solver medians at n=512, 8192 and 16384 were 0.129, 1.425 and 4.626 s. F17 medians were 0.148, 0.979 and 2.951 s. The 8192→16384 change increased M0 by 3.25× and F17 by 3.01×. Matrix entries quadruple over that step, but k/b increase from 8/13 to 16/21, fixture orientation and initialization change, and both iteration counts and host validation contribute. This is a scaling description, not an empirical complexity exponent. All evaluated matrices were controlled dense. Sparse behavior remains unmeasured here.

## Next experiments

1. **Independent workload generalization.** Freeze both K variants and F25, then evaluate on multiple new dense spectra and initializations and independently qualified real sparse matrices. Balance batch order and report validity, operational yield and the three clocks separately. Use fixture/initialization pairs as the unit of comparison.
2. **Matched-size calibration.** Fit on separate 8192 and 16384 development inputs with matched k, block width and layout. Cross-evaluate those fits on independent fixtures. Separate cost calibration from the finishing prior in a prespecified ablation. On development only, force FP64 at registered checkpoints to measure actual finishing work and assess forecasts at equal switch steps. Keep a separate diagnostics run to resolve monitor and synchronization costs.
3. **High-FP64 scientific GPU.** Repeat the exact 8192 and independently qualified 16384 comparisons on a scientific accelerator such as an NVIDIA A100 when available. Use the same validation and fixed controls, and compare direct transfer with hardware-only recalibration. Measure FP32 and FP64 narrow products, cast, monitor and repair on that device before interpreting precision tradeoffs.

Defer 32768. The highest-value gaps are workload independence and calibration attribution, rather than a larger matrix alone.

## Reproduction

From the research checkout with a new output path and space for temporary extraction:

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& .\.venv\Scripts\python.exe -B -m stage_k_cloud_analysis.audit stage-k-cloud3090/stage-k-80calls.tar stage-k-local stage_k_cloud_analysis/replay
& .\.venv\Scripts\python.exe -B -m stage_k_cloud_analysis.contrasts stage_k_cloud_analysis/replay stage_k_local_analysis/data/summary.csv
~~~

[Per-call CSV](stage_k_cloud_analysis/data/calls.csv) · [Medians and IQRs](stage_k_cloud_analysis/data/summary.csv) · [Forecasts](stage_k_cloud_analysis/data/forecasts.csv) · [Fixture identities](stage_k_cloud_analysis/data/fixtures.csv) · [Backup provenance](stage_k_cloud_analysis/data/backup.json) · [Figure PDF](stage_k_cloud_analysis/data/cloud-comparison.pdf) · [Figure PNG](stage_k_cloud_analysis/data/cloud-comparison.png)

[Matched-platform comparison CSV](stage_k_cloud_analysis/data/matched_platforms.csv) · [Forecast figure PDF](stage_k_cloud_analysis/data/cloud-forecasts.pdf) · [Forecast figure PNG](stage_k_cloud_analysis/data/cloud-forecasts.png)

