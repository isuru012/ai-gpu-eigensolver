# GPU Kernel PCA for metro compressor condition monitoring

**Application study proposal • 17 December 2026 • no experiment launched**

Build a replayable monitoring prototype that answers two questions. Can a model of ordinary compressor operation flag reported air leaks without overwhelming an operator? Can frozen AI-generated eigensolver changes shorten retraining while preserving the alarms? Report both outcomes even if a simpler CPU detector wins. The intended user is a maintenance analyst investigating unusual operating periods. This study cannot certify safety, diagnose leak causes or predict remaining useful life.

## 1. Evidence and data contracts

### Primary case

[UCI MetroPT-3, Davari, Veloso, Ribeiro and Gama](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset), [DOI 10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R). Real compressor air production unit on a Porto metro train, February–August 2020. UCI lists 1,516,948 observations and 15 sensor features. Preserve the raw index for tracing and timestamp for ordering. Neither enters the model. No missing values are declared, which does not establish continuous observation.

| CSV fields | Meaning |
|---|---|
| TP2, TP3, H1, DV_pressure, Reservoirs | Compressor, pneumatic panel, separator discharge, dryer discharge and reservoir pressures (bar). Zero dryer discharge can indicate loaded operation. |
| Oil_temperature, Motor_current | Oil temperature (°C), electric current (A) |
| COMP, DV_eletric, Towers, MPG | Intake valve, load solenoid, active dryer tower and load request states |
| LPS, Pressure_switch, Oil_level, Caudal_impulses | Low pressure, dryer discharge switch, low oil indication and flow pulses |

Preserve exact spellings and document polarity from the release. A sampled pulse count cannot establish physical flow without calibration. UCI mentions both 1 Hz and 0.1 Hz. In a partial official archive download, 85,694 complete records starting February 1 contained 78,178 ten-second and 7,494 nine-second intervals, plus gaps including 18,846 seconds. Use elapsed clock time. Check the full distribution, clock reversals, duplicates, DST ambiguities, units, ranges and digital codes before fitting. Keep the supplied clock for report matching unless a verified timezone mapping is available.

| Local study ID | UCI reported high-stress air leak interval, 2020 (source clock) |
|---|---|
| M1 | April 18 00:00–23:59 |
| M2 | May 29 23:30–May 30 06:00 |
| M3 | June 5 10:00–June 7 14:30 |
| M4 | July 15 14:30–19:00 |

Transcription follows the UCI failure table. The repeated failure number and April maintenance date for M2 conflict with the May interval. Preserve the original table, use the reported failure intervals inclusively to the listed minute, and show a sensitivity analysis excluding M2. Do not infer exact onset from maintenance. These are sparse reports from one system. Other anomalous periods may be undocumented. Never interpret every unlabelled timestamp as verified healthy.

### Secondary case

[UCI Condition Monitoring of Hydraulic Systems, Helwig, Pignanelli and Schütze (2015)](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), [DOI 10.24432/C5CW21](https://doi.org/10.24432/C5CW21). A laboratory hydraulic rig repeats 2,205 one-minute cycles. Each row per sensor is one cycle, with 43,680 total readings across 17 channels per cycle. Align by cycle index and within-cycle sampling rate. There is no corresponding calendar failure log.

| Rate | Channels |
|---|---|
| 100 Hz | PS1–6 pressure (bar), EPS1 motor power (W) |
| 10 Hz | FS1–2 flow (L/min) |
| 1 Hz | TS1–4 temperature (°C), VS1 vibration (mm/s), virtual CE cooling efficiency (%), CP cooling power (kW), SE efficiency (%) |

The five profile columns give cooler condition (100/20/3%), valve behaviour (100/90/80/73%), pump leakage (0/1/2), accumulator pressure (130/115/100/90 bar) and stable flag (0 stable, 1 possibly unsettled). Keep these outside features. A complete profile entry extracted from a partial archive gave 10 stable and 11 unsettled fully nominal cycles out of 2,205. Recheck after full download. Ten stable cycles cannot support the primary split or width-13 experiment.

Instead test one component at a time, starting with cooler efficiency. Train on stable cycles nominal for that component only, report the other fault mixtures and stratify by them. Group contiguous runs of identical profile together, hold out entire runs, and check that training and calibration have independent nominal groups and test has both classes. Publish group assignments before scoring. If insufficient, restrict to descriptive score distributions. Summarize each channel at native rate over a cycle, exclude virtual channels primarily to reduce proxy leakage, then assess them separately. Refit locally. Report cycle PR-AUC, false positive fraction and sensitivity by severity. This tests portability of the method, not transfer of metro weights or field lead times.

Both UCI records specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain authors, DOI, source, license and transformation notices with derivatives. Full downloads timed out during planning. Before analysis, verify ZIP integrity, save SHA-256 of archives and extracted files, access dates, schema, counts and report transcription. The prefix checks above are preliminary. Keep source files immutable and local.

## 2. Proposed locked analysis

The choices below are prospective engineering hypotheses. Freeze them and the data audit before inspecting test scores. No Phase 1 or 2 dataset, implementation, certificate or acceptance rule changes.

1. **Partition first.** Use February as presumed ordinary training following UCI's first-month suggestion, March for alarm calibration and April through the end of recording for one locked test replay. No tuning using the four events. If March proves unusable, document a new split before scoring. Never shuffle windows across periods.
2. **Causal features.** At each minute boundary t, use the preceding five minutes (t−300 s,t]. This gives roughly 30 readings and one-minute reporting resolution. Reset at split boundaries, conflicting timestamps and gaps above 30 seconds (about three usual intervals). Require at least 24 complete timestamps and coverage within 15 seconds of each edge. No interpolation across outages. Emit unavailable status with reason and reset alarm history. Track eligible minutes by day and event. Check raw clock order before sorting.
3. **Feature vector.** Seven analog signals each contribute mean, population SD, minimum, maximum and least-squares slope against elapsed seconds. Eight binary signals each contribute fraction high and number of adjacent held-state changes, giving 51 features. Record load-state mix and inspect alert rates by mode. Freeze training means and SDs, removing constant features and warning on newly changing constants. No scaling on future data. Report high residual periods alongside original units.
4. **Training subset.** Use every eligible training minute as the pool. Generate one seeded permutation (NumPy PCG64, 71) and take nested prefixes without replacement, sorted by timestamp after selection. Use identical IDs across methods. Log overlap and day/load coverage. Never duplicate windows to reach a target. A secondary nonoverlap analysis can estimate redundancy. Validation and test always score every eligible minute.
5. **Kernel.** Follow the RBF convention in [fixtures.py](gpu_application/fixtures.py). Fix bandwidth once using a seeded 512-window subset of the smallest training set, so scaling n does not change bandwidth. This changes the historical first-512 selection to reduce time-order bias. Let d be the median strictly positive distinct-index squared distance in that sample. Stop if undefined. Use gamma = 1/(2d), making similarity at that distance about 0.607. Fix k=8 for continuity with dense development. Neither choice is claimed optimal.

### Exact scoring contract

For standardized training rows x_i, form K_ij = exp(−gamma ||x_i−x_j||²). Compute distances in FP64 blocks, investigate materially negative squared distances, clip roundoff and set the diagonal to one. Store the **uncentered** training column means m and grand mean g. For H = I − 11ᵀ/n, form C = HKH by subtracting row and column means and adding g, then symmetrize. Never materialize H. Check symmetry and C1 ≈ 0. Centering guarantees a null direction. Compute the largest positive eigenpairs of C, without dividing by n. A covariance convention divides eigenvalues by n and must be converted before comparison.

For a new window x, let b_i = K(x,x_i), u = mean(b). Then

- c = b − m − u1 + g1 and c₀ = 1 − 2u + g.
- For C V = V Λ with VᵀV = I, coordinates are z = Λ^(−1/2) Vᵀc. Training coordinates are V Λ^(1/2).
- Score Q = c₀ − zᵀz. This is squared distance to the retained subspace in centered feature space. A large score means the window contains patterns poorly represented by the learned components. No inverse transform or sensor-space preimage is required.

This follows the novelty measure of [Hoffmann, Pattern Recognition 40 (2007), 863–874](https://www.sciencedirect.com/science/article/pii/S0031320306003414). Save the training scaler, rows, gamma, m, g, V and Λ. Never recenter on the prediction batch. Flag nonpositive retained eigenvalues, tiny boundary gaps and negative raw scores. Keep raw Q for audit. Clamp only verified roundoff for display. Unit-test training projection, score identity, batch-size invariance, sign flips and rotations of repeated eigenspaces.

### Alarms and endpoints

Use the CPU reference March 99.5th percentile (linear quantile) as a provisional high-score cutoff for each training size. This targets roughly 1 in 200 calibration minutes before persistence, not a guaranteed false-alarm rate. Share the exact reference cutoff across eigensolvers to expose numerical disagreement. Calibrate PCA and Isolation Forest separately by the same rule. Report a secondary matched alarm-budget comparison selecting the lowest cutoff among March quantiles 0.95, 0.975, 0.99, 0.995 and 0.999 meeting at most one episode per seven observed days. Record infeasibility. This is a proposed analyst workload target requiring stakeholder confirmation.

Require three consecutive eligible scores strictly above threshold, alarm at the third minute, close at the first nonexceedance or gap. Merge episodes separated by at most 10 continuously observed minutes for counting. No backdating. Match alarm **onsets** chronologically within reported intervals, at most one credit per event and one event per alarm. Report pre-existing active alarms, repeat alerts and unmatched onsets separately. Show each event's coverage, detection delay, misses and unobservable status. Give hits out of four and hits among events with at least three consecutive covered minutes. Count unmatched outside-event onsets per observed outside-event day (eligible minutes / 1440), time in alarm and episode precision against reports. Call these apparent false alarms. Separately show warnings within six hours before onset, without relabelling them as detections. Report timestamp PR-AUC only secondarily, with no point adjustment. Long events otherwise dominate. See [Tatbul et al., Precision and Recall for Time Series (2018)](https://arxiv.org/abs/1803.03639) for range-aware evaluation. The matching convention here is study-specific.

## 3. Comparative experiment and falsifiable hypotheses

| Question | Primary comparison | What would challenge the claim? |
|---|---|---|
| H1. Nonlinear structure helps detection | CPU KPCA versus linear PCA and Isolation Forest at matched March workload | Equal or fewer events detected with more unmatched alarms or worse delay |
| H2. Frozen changes transfer | Each nominee versus original GPU on paired identical matrices and starts | Median valid fit speedup ≤ 1, or speedup confined to the solve |
| H3. Numerical acceptance protects decisions | Compare score errors, alarms and event matches against CPU | Any gate-passing implementation changes a reported event decision |
| H4. Scaling improves practical utility | Nested sizes, fit cost, latency and event burden | More memory and time without better detection or stability |

**Reference and detectors.** Use [scikit-learn KernelPCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html) with RBF, explicit gamma, dense eigensolver, eight components and inverse fitting disabled. Compute c₀ externally and subtract squared transform norms. For the common-matrix numerical comparison use independent SciPy symmetric dense eigh on C for at least nine leading eigenpairs, checking its residuals and gap. Use uncentered K if passing a precomputed kernel to sklearn. Cross-check the two CPU paths before GPU use. Include [linear PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) with full SVD and k=8 using squared standardized reconstruction error, and [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) with 100 trees, max_samples='auto', seed 71 and negative score_samples. These conventional defaults are low-cost controls. All methods share training rows and causal features. Never fit on test alarms.

**Frozen GPU path.** Reuse the original and all six distinct hashes listed in [Phase 2 protocol](PHASE2_NUMERICAL_ROBUSTNESS_PROTOCOL.md), verifying source before use through the existing protected worker. Use the dense application direction, largest=True, FP64, k=8, width 13, ortho, tracker present, no preconditioner, 900-step cap. This is a new application setting. Phase 2's smallest direction would select the centered null mode. Check each frozen path supports largest mode. No silent substitutions, shifts or edits. Centered C is PSD in exact arithmetic, so qualify the singular case explicitly and record breakdowns. Reuse the [application scale rule](gpu_application/run.py) with factor one and CPU reference norm L = ||C||₂ from the largest eigenvalue after checking PSD:

    native tol = min(5e−9, 1e−7 / (2 L sqrt(1 + 1e−8)))

This conservative setting is a stopping input, not a proof of accuracy. For deployment cost also test whether the nonnegative PSD trace bound L ≤ trace(C) would be practical in a separately declared future variant. The reference-dependent setting requires accounting for the CPU cost even when amortized.

**Independent validation.** On the CPU require finite, correctly shaped outputs, native convergence for iterative solvers and inherited maxima ||Cvᵢ−λᵢvᵢ||₂ ≤ 1e−7, |λᵢ−λᵢ,ref| ≤ 1e−5 (descending matching), and ||VᵀV−I||F ≤ 1e−8. Report per-pair backward errors ||rᵢ||₂ / ((L+|λᵢ|)||vᵢ||₂), gap λ₈−λ₉, iterations, warnings and largest principal-angle sine from orthonormalized bases. See [Duersch et al., Eq. 9](https://arxiv.org/abs/1704.07458) and [Phase 2 discussion](PHASE2_RESULTS_AND_DISCUSSION.md). A repeated boundary invalidates unique rank-eight subspace claims. Flag gaps unresolved relative to reference errors, withhold equivalence claims and register a whole-cluster follow-up separately. Never compare eigenvector signs directly. Preserve solver failures, invalid scores, memory skips, timeouts and missing calls individually.

**Timing.** Use two comparisons. First supply byte-identical C and initial blocks to GPU backends and the same C to SciPy. Then measure actual fitting from window rows through a usable model, with common preprocessing and scoring code for GPU backends. Pin versions, CPU thread counts, hardware, clocks where available, background load, random arrays and hashes. Log separately:

- ingestion/windowing, scaling, bandwidth estimation, kernel build, centering, host/device transfers, synchronized device-resident solver wall time, upload-through-host-return, model packaging, reference computation and independent checks.
- Direct wall time to validated fit including necessary setup and validation, with both cold and shared-reference accounting. Never sum overlapping timers. Report one-off March calibration separately. Synchronize CUDA before and after measured stages. Exclude dashboard rendering and profiling.
- Peak process RSS and CUDA allocated/reserved peaks, free VRAM, prediction p50/p95 per ready window and throughput for 256-window batches including transfer. Replay identical inputs. Separate five-minute history and alarm persistence delay from inference latency. After fitting, prediction needs kernel evaluations and projection only. Solver optimization alone should not accelerate this stage.

**Affordable schedule.** First qualify original GPU against CPU on 512 and 2,048 windows, one call each with seed 71. Stop for unresolved numerical or data issues. Then use 2,048 and 4,096 plus conditional 8,192 windows. Per size and implementation use one excluded warmup and three measured repeats for each of seeds 71 and 72 (initial block only). Rotate backend order by seed and repeat, record order and heat state. Thus 56 GPU fits per size, 114 including qualification for two sizes or 170 for three. Time CPU controls with the same warmup and repetition structure, recording deterministic duplicates as timing repeats only. Estimate total duration from pilot stage medians and CPU reference timings before expansion. No promised speedup.

Report valid counts over all attempts alongside paired medians, IQR, baseline/candidate time ratios and geometric means over common valid size-seed cells with coverage. A failed fit has no valid time. Show wasted elapsed cost separately. Report all six nominees without selecting on April–August. Fix 4,096 as primary if qualified, otherwise report the shortfall and label smaller results exploratory. Repetitions measure system noise. Windows overlap, events are few and nominees share provenance. Publish an event-by-event table and daily alarm counts, using contiguous week blocks only for descriptive alarm-burden uncertainty. No window-level independence claims or causal feedback comparison.

## 4. Memory and scale

One FP64 Gram matrix costs 8n² bytes. The four-matrix column is a planning allowance for simultaneous distance, kernel, centered and scratch arrays. Actual allocation depends on implementation. Host planning allows six matrices for copies and LAPACK plus streamed data. Both exclude runtime overhead.

| n | One matrix MiB | Four GPU MiB | Six host MiB | 256 × n kernel block MiB |
|---:|---:|---:|---:|---:|
|512|2|8|12|1|
|2,048|32|128|192|4|
|4,096|128|512|768|8|
|8,192|512|2,048|3,072|16|
|16,384|2,048|8,192|12,288|32|

The full raw square would require about 18.4 TB decimal for one matrix. Never allocate it. Stream raw chunks with only trailing window history. Build C once per matched solve set and avoid needless copies. At 8,192 one 13-column FP64 block is 0.81 MiB. Dense products cost roughly 2n² times block width per application, while dense CPU factorization can approach cubic cost. Doubling n can therefore move the bottleneck to the reference.

On the 8 GiB RTX 3060 Ti inspect free VRAM and available RAM before each size. Require the larger of the table allowance and a scaled prior incremental peak to fit with at least 25% free headroom on each device, including additional data buffers. Log and skip if insufficient. This is a conservative operational screen, not an allocation guarantee. Exclude 16,384 initially. Store window IDs, models, scores and small summaries, regenerate Gram matrices from hashes. At 8,192 the training feature array is about 3.2 MiB and eight vectors 0.5 MiB. Budget roughly 1.6 MB per 200,000 FP64 scores per fit before metadata. Check disk availability after the pilot.

Sampling changes the training population but retains exact KPCA on that subset. If more history is necessary, compare separately with [Williams and Seeger, Nyström approximation](https://proceedings.neurips.cc/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf). Select training-only landmarks, form K_nm K_mm^(†/2) features with a documented spectral cutoff, center using training means and evaluate approximation error against exact feasible sizes. This changes the operator. Report landmark selection, discarded rank, score drift and alarm changes separately from solver speedups.

## 5. Minimum useful product and implementation order

1. **Data audit.** Create a small local Python package with loaders, timestamp quality report, causal window generator and split manifest. Test gaps, duplicate times, pulse handling and split resets. Deliver coverage plots and four event timelines before fitting.
2. **CPU application first.** Implement fit, transform, score, alarm replay and event matching as pure functions shared with the dashboard. Test against sklearn on small training and unseen batches. Check that changing future rows cannot change earlier features or scores. Test alarms at boundaries and during outages. Freeze configuration before test replay.
3. **Numerical engine.** Expose solve(operator, k, which, initial_block, settings) returning values, vectors, convergence, timing and memory. Keep validation separate. Connect existing CPU and protected GPU runners via data-only arrays and a reviewed backend allowlist. Qualify, measure and save run manifests, hashes, per-call CSV, scores, episodes and failure logs. Test reference and candidate scoring with identical postprocessing.
4. **Local Streamlit prototype.** Use [file upload](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) for bounded sensor CSVs and a configured local source for larger archives. Validate schema and size. Never load user-supplied pickle, code or arbitrary paths. Show coverage and split summary, explicit fit button and memory preview. Keep runs keyed by input and settings so UI reruns cannot retrain silently. Show sensor traces, score and threshold, shaded outages and reports, onset/delay table, numerical gates, timing breakdown, memory and comparison charts. Export CSV and JSON with units, attribution and hashes. Keep credentials and privileged worker control outside the UI. Use saved results for demonstrations. Mark invalid fits unavailable and display a research-only warning.
5. **Secondary and extensions.** Apply the hydraulic feasibility checks after primary results. Document cases where linear PCA or Isolation Forest is the more useful product. No operational control actions or live safety recommendations.

## 6. Research contribution and decision rule

The useful novelty is measuring the chain from numerical changes to score perturbation to maintenance decisions. For a common centered test vector,

    |Q_gpu − Q_ref| ≤ ||c||₂² ||V_gpu Λ_gpu⁻¹ V_gpuᵀ − V_ref Λ_ref⁻¹ V_refᵀ||₂.

This follows from the quadratic form. Compute scores directly without constructing dense projectors. Small retained eigenvalues amplify inverse sensitivity and small boundary gaps permit subspace rotation. For fixed threshold τ, |ΔQ| < |Q_ref−τ| guarantees the same point decision. Equality needs explicit testing. A single flip can interrupt a three-minute run. Report maximum and p95 score drift, near-margin windows, threshold flips, episode changes and first-alert shifts. Examine disagreement by operating state and outages. Compare against same-backend repeat variability.

Only consider future application-aware feedback if reproducible discrepancies or validated fit-cost tradeoffs remain invisible to existing diagnostics. If all decisions agree and solver cost is minor, prioritize data quality and simpler models. Any future feedback would use development-only margins, subspace error and validated fit time, leaving test failures sealed. No new agent or optimization campaign is part of this plan.

**CheFSI later.** The [existing CPU example](cpu_baselines/chefsi.py) targets a small known lower spectrum. A new backend would map an estimated unwanted interval to [−1,1], amplify wanted upper eigenvalues with a Chebyshev recurrence, reorthogonalize and perform Rayleigh–Ritz extraction. Validate bounds, polynomial degree, overflow control, matrix products and convergence against the same C and detector. Charge bound estimation and filtering time. Never supply unavailable exact test eigenvalues as free cutoffs. Start on small CPU fixtures, then decide whether repeated dense block products justify GPU work. See [Zhou et al., Chebyshev-filtered subspace iteration](https://doi.org/10.1016/j.jcp.2006.03.017).

**First decision point:** approve the data audit and CPU replay before scheduling GPU work. No equipment monitoring claim is justified until the event coverage and alarm burden are known.

