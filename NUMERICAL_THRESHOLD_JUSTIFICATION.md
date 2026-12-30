# Numerical threshold justification

## Conclusion

The three cutoffs are reproducible, prespecified engineering acceptance criteria for the registered FP64 workload suite. Their exact decimal values originated in the CPU pilot. The literature supports independent residual, orthogonality, scaling and subspace checks. The saved measurements establish how demanding these specific cutoffs were on this suite. Neither source supplies a universal application accuracy requirement.

## Origin and implementation

Commit 08a980c (18 October 2026), benchmarks/run_cpu_lobpcg.py lines 37–42, explicitly labels 1e-7, 1e-5 and 1e-8 provisional. The native SciPy tolerance happened to be 1e-7 too. The earlier CheFSI orthogonality assertion and LOBPCG np.allclose eigenvalue assertion are precedents; allclose also uses a relative term. No contemporaneous derivation from physical units, uncertainty, or required downstream predictions was found. d01c273 archived the pilot; f2f1d35 added convergence analysis; 22daaf5 carried the pilot gates into the GPU baseline. Research_Experimental_Protocol_v1.md retained the clustered seed-43 failure and described scale-aware native stopping separately. Preserve this provenance when citing the study.

ai_lobpcg/inputs.py dispatches grids through gpu_autotune/run.py:assess → gpu_performance/cases.py:validate; dense cases use gpu_application/fixtures.py:validate. Both check shape, finiteness and FP64. Values and corresponding columns are sorted together: ascending for the lowest grid eigenvalues, descending for the leading Fashion eigenvalues. Grid references use the known spectrum; the dense comparison uses the prepared CPU reference. For each raw returned column x and its Ritz value λ, the independent validator computes:

| Metric | Definition and treatment |
|---|---|
| Absolute residual | Maximum over requested pairs of r = ‖Ax−λx‖₂. Inclusive gate 1e-7. Scales with A and x. |
| Absolute eigenvalue error | Maximum rank-matched |λ−λref|. Inclusive gate 1e-5, in eigenvalue units. |
| Orthogonality | ‖XᵀX−I‖F, square root of the sum of squared entries of the Gram defect. Raw returned columns, including their normalization errors. Inclusive gate 1e-8. Dimensionless and block-size dependent. |
| Normwise backward error | r / [(‖A‖₂+|λ|)‖x‖₂]. Diagnostic. The dense norm is supplied from fixture preparation; grid norm uses the extreme reference eigenvalues. |
| Additional scale diagnostic | rmax/‖A‖₂ where the norm is logged. Assumes near-unit columns for interpretation. Differs from backward error and from eigenvalue-relative residual r/(|λ|‖x‖₂), which is ill-conditioned near zero. |
| Eigenspace | QR gives Q for full-rank X. With orthonormal target basis U, ‖Q−UUᵀQ‖₂ is the largest principal-angle sine. Grid diagnostics additionally project onto the enclosing cluster and measure leakage of the strictly lower reference modes outside Q. At a split repeated eigenvalue the single target-space sine is undefined. Dense rank deficiency yields no sine. Angles and gaps have no acceptance cutoff. |

The broker requires a RETURNED result, independent PASS, and native converged column count ≥ requested k. Its per-proposal summary requires every planned call, including warmups, to be accepted. All captured original row decisions were reproduced before varying limits. No threshold sweep changes native stopping or determines the iterations/time required by a newly run solver.

## Literature evidence

Page numbers for Duersch refer to the linked author PDF. Application tests stated in prose have no numbered equation.

| Source and locator | Tested quantity and numerical setting | Interpretation |
|---|---|---|
| Duersch, Shao, Yang & Gu (2018), DOI 10.1137/17M1129830, §4.3 p. 11, Eqs. (7),(8) | r/(|θ|‖x‖₂) for the standard problem and ‖Ax−θBx‖₂/(|θ|‖x‖B) for the generalized example; τ=1e-4 | Examples expose scale and near-zero difficulties. |
| Same paper, §4.3 Eq. (9), tolerance specified §6, author PDF p. 16 | ‖Ax−θBx‖₂ / [(‖A‖₂+|θ|‖B‖₂)‖x‖₂], τ=1e-4 in the cited comparative runs except §6.1 | Dimensionless stopping test. The project specializes the diagnostic to B=I. [Author PDF](https://arxiv.org/pdf/1704.07458) |
| Nottoli et al. (2023), DOI 10.1007/s00214-023-03010-y, §4.1 p. 8, prose | Full CI: residual RMS <1e-9 AND maximum absolute component <1e-8 | For n components RMS=‖r‖₂/√n and max component=‖r‖∞. Neither equals the project's maximum column 2-norm. |
| Same paper, §4.2 p. 10, prose | SCF: RMS <1e-7 AND max component <1e-6 | Different downstream accuracy need even within one paper. [Full text](https://arpi.unipi.it/bitstream/11568/1203811/1/TCA_LOBPCG.pdf) |
| Knyazev (2001), DOI 10.1137/S1064827500366124, §§7,10, pp. 517–541 (article) | Vector-normalized residual and invariant-subspace comparisons; no scalar cutoff adopted here | Justifies reporting geometry for clustered spectra. [Paper](https://doi.org/10.1137/S1064827500366124) |
| Dziekonski et al. (2017), DOI 10.4208/cicp.OA-2016-0168, pp. 997–1014 | Algorithm 1 steps 7–8, p. 1002: columns of R=KX−MXΛ are active when ‖Reᵢ‖₂ exceeds the LOBPCG tolerance. Table 3, p. 1008: 1e-3, 1e-4, 1e-5, 1e-6. Page 1009: 1e-5 chosen for subsequent GPU comparisons (shift 4.0; separate PCG-V filtering tolerance 1e-4). | Independent precedent for sweeping absolute Euclidean residual tolerances in a specific generalized FEM problem. This was a native stopping test; it did not determine our pilot values. Verified full PDF SHA-256 c34962685a2a673bfeacc1a754708295e2c76f5d29c9f1e777ea37d6d1127173. [Publisher](https://doi.org/10.4208/cicp.OA-2016-0168) |

## Mathematical interpretation

For symmetric A, expanding a normalized x in an orthonormal eigenbasis gives dist(λ,spectrum(A)) ≤ r/‖x‖₂. This controls distance to *some* eigenvalue. Rank matching and subspace checks catch failures such as converging to the wrong part of the spectrum. The orthogonality gate bounds each squared column norm's departure from one by 1e-8. For a separated spectral cluster, projection of the residual onto its complement bounds the unwanted component inversely with spectral separation. A small residual can therefore coexist with a larger angle on clustered grids. There is no comparable justification for selecting exactly 1e-5 or 1e-8 without an application error budget. Rescaling A and λ by c multiplies both absolute spectral errors by |c| and leaves the backward error invariant.

## Retrospective results

| Archive | Planned GPU calls | Scored | Accepted at registration |
|---|---:|---:|---:|
| Early unsuccessful reference |18|0|0|
| Protected feasibility reference |18|18|18|
| Four feasibility proposals |36|27|27|
| Main reference, upstream and editable |48|48|48|
| Main development A / B |720 / 720|696 / 576|696 / 576|
| Sealed final reference / A / B |16 / 48 / 48|16 / 48 / 48|16 / 48 / 48|

At registration all scored main calls passed. The 168 absent numerical records cannot be classified as numerical failures. All-valid proposals per paired trajectory (A,B) were (9,4), (10,10), (10,10); the imbalance in completed evaluations is concentrated in pair 1. Tightening the residual limit alone to 1e-8 leaves zero completely valid proposals in either arm. Tightening eigenvalue accuracy alone to 1e-11 retains all 53 previously valid proposals, as does tightening orthogonality alone to 1e-10. Tightening orthogonality to 1e-14 retains none. With all three gates tenfold tighter, 116/696 scored A calls and 96/576 scored B calls survive (one sixth in both arms); no proposal passes all workloads. Relaxing all gates tenfold recovers no missing evaluation. These comparisons concern the saved candidates and original nominations. Holdouts were scored independently; reselecting on them would invalidate their role.

The smallest multiplicative safety factors across scored main development calls are about 4.48 for residual, 9.26 million for eigenvalue error and 133 thousand for orthogonality (limit / maximum observed error). Grid backward errors reach 2.79e-9 and angle sines 5.48e-7. Development Fashion maxima are 3.80e-11 and 2.16e-10, respectively. The grid's higher angles despite small residuals are consistent with sensitivity to spectral separation. The observed dense-versus-grid difference alone cannot identify its cause.

## Reproduction and limits

From the repository root run:
~~~powershell
.\.venv\Scripts\python.exe -B analysis/thresholds/analyze.py
~~~

The script verifies each source attempts ledger against its recorded manifest entry. It uses archived validation metrics rather than re-solving or recomputing eigenpairs. Outputs live under analysis/thresholds/results. attempts.csv contains the stage, workload, repetition phase, status, original decision and metrics; candidate_margins.csv gives the worst available errors, additive headroom (threshold minus error) and multiplicative safety factors. Incomplete batches report margins only for available scores. sensitivity.csv varies each limit independently over factors 1e-10 to 1e3 before varying all three together. trajectory_sensitivity.csv retains pair and slot for blocked comparisons. sources.csv records source paths and hashes. The sensitivity and diagnostics figures show proposal outcomes and empirical metric distributions. Non-GPU smoke tests are outside the GPU denominator.

Identical seeds and repetitions are correlated. The three pairs are exploratory experimental units. This analysis cannot establish superiority of either feedback condition, an optimal threshold, or how agents would have responded to alternative feedback. Dense ledgers do not directly include the norm or gap in every row; their backward errors and angle sines are available. Maximum residual components cannot be recovered from column norms alone. Missing exports on unexecuted jobs have no defensible numerical imputation. Any future application protocol should prespecify a scale-aware backward-error target and, when the downstream calculation needs a subspace, an allowable angle and spectral separation derived from that application. Keep the completed campaign's thresholds and results as registered.
