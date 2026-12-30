# Stage L independent sparse finishing-work diagnostic

This prospective diagnostic is separate from the Stage L cost-only ablation. Its RTX 3090 arm has eight batches and 32 slots, with one warmup and three measured calls per cell. The corresponding 3060 Ti plan remains separate and is outside this rental. Neither plan fits or changes a policy.

| Fixture | Dirichlet grid | Dimension | NNZ | Initial seed | Gap after eigenpair 8 |
|---|---:|---:|---:|---:|---:|
| sparse-dev | 48 × 64 | 3072 | 15136 | 33101 | 0.0048494543621 |
| sparse-check | 80 × 96 | 7680 | 38048 | 33201 | 0.0005462604979989 |

Use the standard five-point Laplacian with unit weights. Analytic eigenvalues are 4 − 2 cos(πp/(m+1)) − 2 cos(πq/(n+1)); the corresponding normalized grid eigenvectors are products of Dirichlet sine modes. Both target boundaries are resolved. Compare M0, F8, F17 and F25 at identical FP64 initial blocks (width 13) and eight smallest eigenpairs. The switch checkpoints span early and later mixed progress and include the F17 anchor used in the cost-only prior. The RTX 3090 order is F25/F17/F8/M0, then M0/F25/F17/F8. Retain native tolerance 5e-9, method ortho and the 900-step solver cap.

Require native convergence of at least eight columns and independent FP64 validation with maximum absolute residual ≤ 1e-7, maximum absolute eigenvalue error ≤ 1e-5, Frobenius orthogonality error ≤ 1e-8 and a defined target subspace diagnostic. Report backward error and largest principal-angle sine separately, with no new numeric acceptance thresholds. Preserve timing, failures, early stops and missing exports. No extra GPU repetitions are allocated.

**Hypothesis.** The frozen dense F17 prior of 31 FP64 finishing steps underestimates observed finishing on fresh sparse grids. The prespecified comparison is observed minus 31 for F17, reported for each fixture separately. Use the three measured calls to report a cell median and range. F8 and F25 are secondary route contrasts and M0 is the no-switch control. Report solver time and valid time separately. Report actual switch and recovery counts; do not impute finishing counts when a policy stops before switching or never returns a valid solution.

Positive evidence means both valid F17 cells exceed 31 finishing steps across their measured ranges. If neither exceeds 31, report that the underestimation did not reproduce on these inputs. Mixed signs, uncertainty at the boundary, incomplete coverage or a different executed switch are inconclusive. Separate timing effects from finishing-work effects. Shapes change dimension, gap and spectrum together, so this diagnostic cannot isolate gap causality. There are two independent fixtures; technical repetitions provide timing dispersion only.

**Forecast semantics.** A residual observed in the mixed iteration uses the working operator products. The adaptive Stage L monitor independently recomputes residuals with the FP64 operator and compares monitored checkpoints. The traces may summarize working norms, and their before/after or across-step contraction is a proxy only. Do not label proxy predictions as the adaptive forecasts, compare their errors as though their inputs were identical, or infer an unobserved FP64 checkpoint residual. If the trace has no working observation at a requested checkpoint, mark it unavailable. Recovering comparable FP64 checkpoint measurements would require a separate prospective diagnostic with its cost accounted for. No policy fitting or use of former Stage L evaluation matrices for tuning is authorized.
