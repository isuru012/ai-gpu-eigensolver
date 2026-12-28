# Spectral separation and the marginal value of eight mixed iterations

**Exploratory, post hoc, dimension 4096 only.** The screen found a real ordering in these records. It did not identify a causal gap effect or locate the optimal switch over all possible iterations.

## Observed evidence

Elapsed ratios below are F25 divided by F17. A value below one favors F25. W=0.1, N=0.0001. The table lists both starts rather than counting triplicate timings as independent problems.

| g8 | g13 | seed 181 | seed 182 | FP64 steps saved respectively |
|---|---|---:|---:|---|
| W | W |1.1270|1.1759|1,1|
| N | W |1.0539|1.1108|2,1|
| W | N |0.9640|0.9242|3,4|
| N | N |0.9170|0.9269|4,4|

The geometric means grouped by g13 are 1.11603 and 0.93287 (ratio of ratios 1.196). Grouping by g8 gives 1.04238 and 0.99878 (1.044). Thus the g13 design contrast separates the observed timing ratio more strongly. The requested gap still matters, as the two wide-g13 rows illustrate. Solver-only ratios 1.13363 and 0.92431 give the same direction.

Write T(s)=L(s)+Q(s)+H(s)+O(s) for mixed time, repair, FP64 finishing and other costs including validation. Switching later pays when H(17)−H(25) exceeds the extra L, Q and O. Using the mean of four paired differences of measured cell medians in each stratum gives:

| g13 | Added mixed ms | Saved FP64 steps | Saved FP64 ms | Net valid ms F25−F17 |
|---|---:|---:|---:|---:|
| W |40.68|1.25|15.98|+26.07|
| N |38.58|3.75|56.19|−18.84|

Separate medians need not add. These stage times account for the direction and most of the size. The return from continuing in mixed precision appears to depend on how much useful progress is left. The records do not warrant a constant per-iteration cost model.

Let r(t) be the maximum of the first eight internal residual norms. Over the matched prefixes, the geometric mean of (r(17)/r(8))^(1/9) is 0.3420 W versus 0.4126 N by g13, compared with 0.3737 versus 0.3776 by g8. A larger factor means slower contraction. At step 17 r is about 1.03e−6 versus 1.10e−5. At step 25 both are near 3e−7 (3.13 and 2.99 ×10⁻⁷). That is consistent with diminishing returns near the precision of FP32 products on this scale. A plateau in an internal residual does not prove an attainable true-residual floor. Column maxima can change identity. The working norms through step 17 matched exactly.

All final native and independent gates passed. No native-stop or reserve trigger explains the reversal. Final orthogonality defects below 1.54e−14 give no evidence of a lasting defect. Cold comparisons support retaining the approximate basis. Switch vectors, switch orthogonality, per-step Ritz spectra and true fixed-policy residuals were not saved. Shorter finishing is an indirect indicator of progress, not a direct angle measurement. Treat the restart initialization sample separately since the upstream first update forms a basis before the normal active Ritz assignment. Do not fit a contraction across this discontinuity.

Median relative timing range (max−min)/median within the three calls at 4096 was 1.84% F17, 1.52% F25 and 2.06% M3d. Only W/N start 181 has overlapping F17/F25 ranges. Within each spectrum order was reversed on the second draw. F25 ran earlier and later in each stratum, yet signs agreed. This weakens a simple first-run explanation. Spectra ran in fixed order and the orientations changed with starts. Thermal state, boost clocks and background contention were not independently logged. A confidence interval from 24 independent observations would misrepresent eight linked cells. The tabulated ranges and leave-out checks describe observed variability only.

## Which gap?

The [fixture](phase3_mixed_precision/study.py) symmetrizes Q diag(λ) Qᵀ with ascending linear segments 1–8 from 0.25 to 0.5, 9–13 from 0.5+g8 to 0.8, and 14–n from 0.8+g13 to 2. Thus κ₂=8. The requested subspace ends at k=8. The solver maintains b=13 directions, including five extra directions that may absorb nearby unwanted components.

| Quantity | Wide | Narrow |
|---|---:|---:|
| g8/λ8 |0.2|0.0002|
| g13/λ13 |0.125|0.000125|
| either gap / ‖A‖₂ |0.05|0.00005|
| λ14−λ8 |0.4|0.3001|
| (λ14−λ8)/(λn−λ14) |0.36364|0.25010|
| (2−λ14)/(2−λ8) |0.73333|0.79993|

The last three rows vary with g13. The last is an illustrative shifted-power attenuation factor for component 14 relative to 8 under 2I−A. For a degree-m Chebyshev filter on [a,2] with a=λ14, map λ to (2+a−2λ)/(2−a). Normalizing at λ8 bounds unwanted magnitude by 1/|T_m(1+2(a−λ8)/(2−a))| because |T_m|≤1 inside [−1,1]. This calculation assumes the padding directions are accommodated and describes a polynomial filter. LOBPCG does not apply that fixed polynomial. Neither ratio is its predicted contraction rate.

Crucially g8 moves four padding eigenvalues while g13 moves 4,082 of 4,096 eigenvalues, leaving only the tail endpoint fixed. The screen cannot distinguish local separation, effective target-to-tail distance, density, and a change in the convergence of the entire unwanted spectrum. A tiny g13 need not make the requested space ill-conditioned. Conversely a tiny g8 can amplify target-vector sensitivity even with a wide g13.

## Literature evidence and boundaries

Focused review of primary work on convergence, oversampling, perturbation and precision allocation. Equation locations refer to the linked versions.

- [Knyazev (2001), SIAM J. Sci. Comput., DOI 10.1137/S1064827500366124](https://epubs.siam.org/doi/10.1137/S1064827500366124) develops local optimization with a three-term recurrence. Local optimality concerns a trial space, not minimum wall time over switch policies.
- [Zhou and Neymeyr, Theorem 4.5](https://arxiv.org/pdf/2206.00585) analyzes individual Ritz convergence for block preconditioned gradient methods. [Zhou, Knyazev and Neymeyr, Theorem 3.2, (3.3)–(3.4)](https://arxiv.org/pdf/2211.01499) give cluster-robust bounds for filtered block iterations using a restricted subspace excluding intermediate eigenvectors under their hypotheses. Reverse the ordering for smallest eigenvalues. The first excluded direction can matter even when the immediately adjacent target direction is close. Applying those bounds as exact predictions for restarted mixed LOBPCG would require additional proof.
- [Winkelmann, Springer and Di Napoli, ChASE, PDF p. 10 and §4.1.1, (7)](https://arxiv.org/pdf/1805.10121) explicitly relate extra vectors to the separation of the last target and the first direction beyond the enlarged space. Chebyshev filtering provides a useful comparison. The relevant separation there is λ14−λ8, not necessarily λ14−λ13.
- [Yu, Wang and Samworth, Theorem 2](https://arxiv.org/pdf/1405.0680) bound subspace perturbation in terms of population separation and perturbation size. Applied to an exact perturbed symmetric eigenproblem, the target boundary matters. Rounded products need not equal one fixed symmetric perturbation. [Duersch et al., Eq. (9)](https://arxiv.org/pdf/1704.07458) motivate normwise backward error independent of forward subspace accuracy. Neither result prescribes a switch.
- [Kressner, Ma and Shao, §3 and Theorem 2](https://arxiv.org/pdf/2302.12528) study lower-precision preconditioning and mixed eigensolver components with analysis for PINVIT. The present operator products and QR warm restart are different. [Mixed-precision Jacobi](https://arxiv.org/abs/2501.03742) provides related work on using a lower-precision approximate basis for high accuracy. [Adaptive mixed PCG](https://arxiv.org/abs/2505.04155) is an analogy for precision control in linear solves, not evidence of an eigenvalue-gap switch law.

I found no verified theorem or empirical calibration in these sources mapping the local working-boundary gap to a time-optimal LOBPCG precision switch. This focused search cannot establish absence or priority. A testable hypothesis is that a slower-decaying residual leaves more progress available before FP32 noise dominates. A rival hypothesis is that a convergence-rate signal explains the timing equally well without estimating any gap. Stage G should test both.
