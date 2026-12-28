# Phase 2 results and discussion

## Summary for supervisors

Changing the units of the same matrix changed whether the old accuracy test accepted the result. All seven solvers still found the requested eight-dimensional space accurately. Every benchmark solve took 21 iterations, even when the gap just above the target shrank by a factor of 1,000. The optimized versions generally saved a few milliseconds, with occasional slowdowns. The study identifies a reason to explain scale to an optimization agent. It leaves open whether more feedback helps agents make better choices.

## Evidence and accounting

The offline audit verifies registration c49447678e379ae86a5a958c173bbf167fbaf99d4e017cc7355efdd04ab83f0c, registered code and validator digests, nine operators, three starts, reference basis, six frozen nomination links and seven source hashes. It matches all 130 terminal manifests against their directory contents, compares batch assignments to the regenerated schedule, checks restricted account, GPU, PyTorch revision, raw rows and recorded pre/post runtime pins, and recomputes metrics for each archived FP64 eigenpair block. Metric comparison uses relative 1e-7 and absolute 1e-15 solely for cross-computation agreement; pass decisions use the registered gates exactly. The audit relies on the registered staging code and integrity receipts for execution provenance; temporary worker inputs are no longer separately observable. Phase 1 reference, proposal and final manifests, paired releases and prior threshold-study source ledger hashes verified. This covers the recorded evidence, not an exhaustive snapshot of every historical local file.

| Stage | Batches | Warmups | Measured | Returned / native / scale-aware | Historical pass | Historical fail |
|---|---:|---:|---:|---:|---:|---:|
| Qualification |4|4|4|8 / 8 / 8|4|4|
| Benchmark |126|126|252|378 / 378 / 378|252|126|

Zero missing, skipped, interrupted, timed-out, warning-bearing or nonconverged calls. Zero scale-aware failures. All 130 historical failures were residual-only at scale 1024. Each implementation contributed 54 benchmark calls including 18 warmups. Total recorded batch wall time 6,810.85 s (113.5 min), including protected staging and integrity work. Peak PyTorch allocation across calls was 12.16 MiB, excluding driver/context overhead.

## Mathematical results

The controlled contrast uses A=s Q diag(d) Qᵀ with common Q and matched starts. Multiplying A and Ritz values by s multiplies the absolute residual by s. The denominator (‖A‖₂+|λ|)‖x‖₂ scales identically, so η is invariant in exact arithmetic. The measured median results below pool the 14 implementation/start medians in each cell. Each start median uses two measured calls.

| Spectrum | Residual at 1/1024 | At 1 | At 1024 | Median η at each scale | Median sin θ at each scale |
|---|---:|---:|---:|---:|---:|
| Separated |1.0204e-11|1.0449e-8|1.0700e-5|3.5502e-9|2.4002e-8|
| Wide clustered |1.1289e-11|1.1560e-8|1.1837e-5|3.8533e-9|2.8453e-8|
| Narrow clustered |1.0877e-11|1.1138e-8|1.1406e-5|3.7128e-9|2.7876e-8|

H1 is supported. For each family the median absolute residual spans a factor of 1,048,576. At the largest scale, applying the historical 1e-7 cutoff penalizes all implementations alike. An absolute limit can still be appropriate where physical units dictate error. Duersch et al., §4.3 Eq. (9), motivates normwise normalization. Dziekonski et al., Algorithm 1 steps 7–8 and Table 3, illustrate application-specific absolute tests on a generalized problem. [Duersch et al.](https://arxiv.org/pdf/1704.07458#page=11) · [Dziekonski et al.](https://doi.org/10.4208/cicp.OA-2016-0168)

H2 received no support in this design. With the same clustered target, reducing the normalized gap from 0.05 to 0.00005 gave a median matched narrow/wide angle-sine ratio of 0.978 and iteration ratio 1.000. Across benchmark measurements, the maximum sine was 2.882e-8 against 1e-4. No small-error, inaccurate-space example occurred. The maximum normalized eigenvalue error was 4.552e-15, maximum absolute eigenvalue error 9.323e-12 and maximum Gram defect 1.303e-14. Interior multiplicities make individual eigenvectors nonunique, hence comparing spans by QR projection is essential.

For unit x, project Ax−λx on the unwanted eigenbasis. Each coefficient is multiplied by an unwanted eigenvalue minus λ. Dividing the projected residual norm by the nearest such separation bounds unwanted leakage. Summing squared bounds over columns yields a block Frobenius bound, with an additional inverse smallest singular value factor when orthonormalizing X. The bound weakens as separation shrinks; actual leakage need not grow. For example, choosing the ninth exact eigenvector instead of the eighth gives zero residual and a wrong target space. This is a mathematical example only. Here width 13 exceeds k=8 and only eigenvalue 9 moved. The wider search space can represent both sides of the boundary, while separation beyond the block is fixed. This offers a plausible explanation for identical iterations. Testing it requires varying that separation independently. [Yu, Wang and Samworth, §2, Theorem 2, related perturbation bound](https://arxiv.org/pdf/1405.0680) · [Nottoli et al., §2](https://doi.org/10.1007/s00214-023-03010-y)

Qualification isolated native tolerance within each of two cells at seed 101. Tightening 5e-9 to 5e-10 raised wide/small iterations 22→24 and reduced η from 2.76e-9 to 3.87e-10. Narrow/large rose 22→25 and η fell from 3.30e-9 to 2.72e-10. Its absolute residual fell from 1.015e-5 to 7.25e-7, still above the historical cutoff. One measured call per setting limits inference. All benchmark calls used 5e-9. Retrospectively tightening only the backward gate tenfold rejected 252/252 measured calls; the other three individual tenfold tightenings retained all. Joint tightening therefore retains none and joint relaxation retains all. This sensitivity rescoring cannot predict changed native solver behavior.

## Performance and exploratory comparison

Times are medians across 18 workload/start medians, in ms. Solver timing uses CUDA synchronization. Total spans upload through CPU return. Valid cost adds recorded independent CPU validation to total, excluding staging, queueing and handoff. All calls satisfied native and scale-aware requirements, so first-attempt cost is observable. Under the historical criterion, valid time at high scale is unavailable. Each speedup is a geometric mean of 18 matched reference/implementation ratios. Consequently ratios of the displayed summary medians can differ from speedups.

| Source | Solver | Total | Valid cost | Solver × | Total × | Valid × | Phase 1 holdout total × |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ref |83.46|84.08|93.05|1|1|1|1|
| 1A |81.40|81.93|91.69|1.0363|1.0366|1.0370|1.135|
| 1B |80.53|81.06|90.73|1.0354|1.0357|1.0350|1.151|
| 2A |79.36|79.85|89.39|1.0693|1.0692|1.0630|1.195|
| 2B |79.07|79.58|89.43|1.0620|1.0622|1.0584|1.187|
| 3A |80.33|80.92|90.64|1.0409|1.0410|1.0419|1.217|
| 3B |78.54|79.10|89.01|1.0645|1.0642|1.0614|1.171|

Aggregate gains transferred partially. Across nominee/workload contrasts the range was 0.903× (2B, separated unit scale) to 1.232× (2A, separated small scale). H3's proposed loss of angle accuracy past the gate did not occur. Equal iteration counts make per-iteration work and timing variability plausible explanations for time differences. Phase 1 had different sizes, sparse and dense operations, and a different aggregation over seeds. These phases do not isolate problem difficulty. Two timing observations per start, fixed matrix orientation and no randomized hardware replication limit precision.

A denotes runtime-only training and B correctness-aware. The three B/A aggregate total speedup ratios were 0.9991, 0.9935 and 1.0222 (median 0.9991). Valid-cost speedup ratios were 0.9981, 0.9957 and 1.0187. B led once. Median backward-error ratios ranged from 0.99979 to 1.00021. Both arms passed every scale-aware evaluation. The trajectory pair is the independent comparison unit. Report the observed range as dispersion, not a confidence interval. With three pairs, a two-sided exact sign test cannot attain p below 0.25 even under unanimous signs. No superiority or causal effect follows from these selected frozen programs.

## Next experiment

There is a ceiling on binary correctness and convergence feedback here. Adaptive diagnostics are motivated by the unit-dependent disagreement, but an advantage for adaptive optimization remains untested. Prefer a prospective matched study with several independent orientations, variation in the gap beyond the search block as well as the target gap, clusters ending at complete boundaries, and controlled conditioning. Preregister the matrix distribution and qualification using only the original solver. Retain easy and difficult cases, equal budgets and hidden final tests. Compare existing feedback conditions before adding complexity. Give diagnostic feedback on dimensionless headroom, absolute units, angle sine, separation, residual-to-gap ratio, Gram defect, convergence prefix, cap usage, and validation-inclusive cost. Trigger explanations on scale disagreement or low margin without prescribing an edit. Distinguish infrastructure failure from poor numerical accuracy.

For kernel PCA, use fresh disjoint images, centered kernels, leading complete clusters and a trusted CPU spectral reference. Measure projection or reconstruction error on unseen images as well as principal angles and wall time. For CheFSI use the same known spectra first, record the unwanted interval and polynomial degree, monitor filter amplification and basis rank, and charge filtering, QR and Rayleigh–Ritz to valid cost. Compare matched operator applications and accuracy before attempting a new optimization study. Neither extension was run.

## Reproduction and figures

From the repository root run the following read-only analysis against the private archives with assertions enabled.

~~~powershell
.\.venv\Scripts\python.exe -B -m analysis.phase2_results
~~~

[Tables and paired PDF/360-dpi PNG figures](analysis/phase2_results/) include verified calls, manifest hashes, matched timings, per-workload speedups, implementation summaries, sensitivity and paired effects. Residual and backward plots show medians and min–max envelopes. Gap plots use unit scale, each start and all sources; coincident curves overlap. The reliability plot uses measured pass percentages. Transfer plots compare separately normalized phase results.
