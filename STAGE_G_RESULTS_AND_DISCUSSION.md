# Stage G results and dissertation discussion

F17 was fastest in all 16 registered cells. A narrower 13–14 gap at fixed first excluded eigenvalue and fixed tail did not reproduce the Stage S reversal.

| Method | Solver speedup | Upload through return | Valid-solution speedup |
|---|---:|---:|---:|
| M0 | 1 | 1 | 1 |
| F17 | 2.0163× | 1.9347× | 1.8484× |
| F25 | 1.7046× | 1.6567× | 1.6017× |
| M3d | 1.8035× | 1.7490× | 1.6832× |

F25 took between 6.95% and 20.89% longer than F17 across the observed cells. The three measured-call ranges did not overlap for any F17/F25 cell. This describes machine repeatability on these inputs. Two orientations and two starts provide a limited basis for generalization.

## Matched contrasts

Each entry compares the F25/F17 valid-time ratio in the intervention with the same ratio in its registered matched control. The geometric mean summarizes relative movement. A negative percentage means the intervention made F25 more competitive.

| Intervention | Paired cells | Change | Observed paired range |
|---|---:|---:|---:|
| Local gap, versus wide | 4 | +1.85% | −3.47% to +6.31% |
| Effective distance, versus local | 2 | −6.71% | −6.75% to −6.66% |
| Denser tail, versus wide | 2 | −3.88% | −4.96% to −2.79% |
| Requested gap, versus wide | 2 | +3.62% | +0.98% to +6.33% |
| More aligned start, versus wide | 2 | +1.98% | −1.03% to +5.09% |

The primary prediction called for a negative local-gap contrast. The estimate is positive with mixed signs. The effective and tail contrasts support investigating global separation and distribution, although each has only two draws and neither changed the ordering. A narrow target gap and improved start show no useful evidence of making the later switch preferable in this design. The aligned input improved initial target projection, while benefits can reach both policies and the FP64 baseline. Repeated GPU timings quantify dispersion, not independent statistical units. No population confidence bound or significance claim is justified. Timing spans and paired ranges are in the CSV.

## Why later switching cost more

M0 took a median 20 steps. F17, F25 and M3d had the same median five FP64 finishing steps. Their mixed phases took about 85, 124 and 109 ms. Separately, FP64 finishing medians were about 91 ms for all three. F25 added eight mixed steps and saved at most one FP64 step per cell. M3d scheduled later switching and accurate residual checks, saving one FP64 step on seven cells and zero on nine. The extra mixed work and monitoring were therefore rarely repaid by finishing savings. QR repair medians were roughly 1.5–1.7 ms. The separate medians need not add to the total. An accurate check costs both an FP64 operator product and a host decision, and phase timing does not isolate those costs.

In Stage S, the narrow working-gap construction simultaneously lowered λ14 and moved almost the whole tail. In its narrow stratum F25 saved 3.75 finishing steps on average. Stage G deliberately decoupled these movements. Even the effective arm holds the entire tail above λ14 in place. A local interval can change while dominant unwanted components continue to decay at similar rates. An effective target-to-unwanted separation can matter for block convergence, but the useful mixed work also depends on Ritz progress, product rounding and operation costs. Stage G has no switch vectors or operation trace that would uniquely identify the mechanism. [Block Ritz bounds, Theorem 3.2](https://arxiv.org/pdf/2211.01499) · [Stage S spectral analysis](SPECTRAL_GAP_SWITCHING_INVESTIGATION.md)

## Contribution and next test

The dissertation can report the successful confirmation of FP64-finished mixed precision on these synthetic problems, then show a preregistered negative result for a proposed local-gap explanation. That negative result rules out a simple rule of thumb on the tested fixtures and motivates an actual cost-benefit model. It leaves open other spectral distributions, scales and starting angles. All 256 passed, so Stage G cannot distinguish reliability among the methods. Stage H tests transfer to actual Gram and thermal operators and a sparse analytic reference. An adaptive and AI comparison becomes worthwhile if transfer reveals disagreement in reasonable switches that is predictable from affordable online signals.

[Audit](STAGE_G_INDEPENDENT_AUDIT.md) · [Vector figure](stage_g_results/stage-g.pdf) · [360 dpi PNG](stage_g_results/stage-g.png) · [Matched contrasts](stage_g_results/contrasts.csv)
