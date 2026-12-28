# What is worth investigating?

## Handoff for supervisors

A calculator that rounds every intermediate result can work faster but eventually stop making useful progress. We keep an accurate copy of the matrix. We occasionally need to ask whether the cheaper calculation is now as inaccurate as the remaining error. Our first prototype asks at every step, then keeps the directions already learned and finishes in high precision. The research question is whether preserving this progress saves enough time to pay for checking it. A second question is whether an AI that sees these measurements chooses better rules than one seeing time alone. A finding that checking costs more than it saves would be useful.

## Evidence motivating a new question

- [Progress](RESEARCH_PROGRESS.md), [checkpoint](RESEARCH_CHECKPOINT.md) and [threshold history](NUMERICAL_THRESHOLD_JUSTIFICATION.md) document CPU clustered seed 43, 15/25 valid initial scaling measurements, larger cap failures, grid convergence at step 462, and Fashion 2048 stopping at step 14 yet missing the external residual criterion. Native success did not guarantee user accuracy. Two tighter scale-aware variants recovered. A native stop without an independent pass is a contract mismatch, not proof of a solver defect.
- [Phase 1 registry](PHASE2_NUMERICAL_ROBUSTNESS_PROTOCOL.md) gives 696/696 scored A and 576/576 scored B successes, 24 and 144 missing scores respectively, and 112/112 valid finals. The isolated pilot included a B1 startup timeout. Keep infrastructure and budget exhaustion separate. A timing log is necessary to infer actual overruns. Missing rows are not evidence of numerical inferiority. Holdout total speedups 1.135–1.217× aggregate, Fashion 1.275–1.445× and grid 1.010–1.055×. Correctness-aware led one pair of three. Private frozen source hash checks passed for seven distinct implementations. Diff inspection showed consolidated convergence transfers and AS projection reuse in pair 1 and 2A, and initial AX reuse in 2B and pair 3. No such changes are bundled with the M0–3 contrast.
- [Phase 2 findings](PHASE2_RESULTS_AND_DISCUSSION.md) show 378/378 native and dimensionless passes in 21 steps each. Of these 126 missed historical residual limits at scale 1024 while normalized errors stayed nearly unchanged. The eight qualification calls add four historical failures. Median paired B/A aggregate total speedup ratio was 0.9991. Better diagnostics did not have much opportunity to prevent failures. A narrow target gap inside a wider working block can leave useful extra directions available. Test that explanation by varying the working gap too.
- These findings come from archived analyses and source checks, not new executions. The new stressor changes arithmetic on identical matrices. It can create genuine product error without moving thresholds. Pure single precision may be almost guaranteed to struggle with an eight-vector 1e−8 orthogonality test. M1 is a negative control, not a fair sole competitor. If every mixed policy fails or every sensible policy passes, a ceiling or floor still obscures feedback effects.

## Novelty comparison

| Existing contribution | Remaining limitation for this question | Proposed contribution | Evidence required | Novelty risk |
|---|---|---|---|---|
| Kressner, Ma, Shao reduce factor and orthogonalization cost | No active preconditioner in our path | Isolate inaccurate operator applications | M0/M2 and cast tax | High for fixed mixed |
| Fattebert, Prokopenko reduce eigenfunction storage | Different return and storage contract | Full precision retained state with independent return | Accuracy, memory, residual gaps | High for precision alone |
| Reliable Krylov updates and eigendecomposition refinement | Correction equations and full bases differ | Test span retention versus abandoning progress | Same prefix and budget, cold and warm controls | High for restart alone |
| Static and empirical tuners | Local error is distinct from stopping and locking | Compare bounded state-dependent policies on two independent gaps | Exhaustive finite controls and held-out workloads | Moderate, needs real predictive evidence |
| AI least squares search and KernelBench | Joint scoring does not isolate feedback disclosure | Randomize numerical disclosure while enforcing identical hidden gates and counting all failed time | Paired trajectories and private selection | Potentially distinctive, no priority claim |
| Earlier project | All scored implementations passed | Identify when disclosure has value beyond elapsed time | Diverse near-boundary decisions and causal design | Weak if monitoring dominates or policies coincide |

**Strongest candidate contribution.** Quantify the region of target gap, working gap and operator-product discrepancy where a retained-span precision switch lowers cost to a verified solution. Then test whether revealing those diagnostics improves sample-efficient policy discovery over runtime alone and an explicitly enumerated human-designed frontier. Do not claim the second result from the first. See [review](PHASE3_LITERATURE_REVIEW.md).

## Application choice

Prioritize dense centered kernel PCA as an external transfer test after synthetic qualification. Fashion has archived product-heavy captures, known inputs and an accuracy failure. Move to [MetroPT-3](REAL_WORLD_APPLICATION_PLAN.md) only if fitting time matters. Use leading eigenpairs, the original FP64 kernel for scoring, common threshold, score drift, alert flips and fitting time. Monitor λ₈ positivity and the boundary gap. Training speed does not accelerate prediction automatically. No dashboard. No assumption that small training sets amortize GPU costs.

| Alternative | Decision |
|---|---|
| Spectral clustering | Public sparse graphs fit well but near-disconnected components, trivial zero modes and sparse synchronization confound this first product experiment. Later compare cluster stability. |
| Repeated simulation solves | Strong opportunity for warm starts and amortization. Needs real sequences and trusted references. |
| Structural engineering | Public sparse stiffness matrices available. Physical modes often require mass matrices, generalized norms and preconditioning. |
| Electronic structure | High repeated cost and relevant CheFSI literature, but distributed physics and accuracy validation exceed a single consumer GPU dissertation. |
| Covariance PCA | Public data and straightforward validation. Direct SVD or sample-space methods may already win. Include a CPU comparator before emphasizing solver gains. |

## Dissertation sequence

1. Application motivation and distinction between residual and validated outcome.
2. Mixed precision, perturbations, orthogonalization and AI tuning literature.
3. Frozen Phase 1 experiment, operational missingness and Phase 2 scaling and gap evidence.
4. New operator precision model, bounded recovery and independent validation.
5. Matched CPU and GPU qualification, performance attribution and two-gap results.
6. Transfer application and, only if justified, isolated policy-disclosure study.
7. Threats, negative results, reproducibility and future work.
