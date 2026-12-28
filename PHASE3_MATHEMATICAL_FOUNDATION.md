# Precision allocation and reliable return

## Model and limits

Real symmetric A, standard problem, k smallest Ritz pairs in qualification. For largest reverse the ordering. X has b working columns, k ≤ b. See [literature](PHASE3_LITERATURE_REVIEW.md). A source FP64 matrix is authoritative even when a product uses a second representation. The prototype does not lower its reference precision.

**Bound under the standard model.** With round-to-nearest, normalized results and no overflow, unit roundoffs are u32 = 2⁻²⁴ ≈ 5.96e−8 and u64 = 2⁻⁵³ ≈ 1.11e−16. They are half the corresponding spacing just above one. For conventional length-n dots and nu < 1 use γₙ = nu/(1−nu). Write Aₗ = A+E, Xₗ = X+F with componentwise |E| ≤ u|A| and |F| ≤ u|X|. Multiplying out and adding the dot-product bound gives

    |fl(AₗXₗ) − AX| ≤ [2u + u² + γₙ(1+u)²] |A||X|.

Absolute values on the right are entrywise followed by a matrix product. Use row nonzero counts for sparse dots where applicable. FP32 to FP64 promotion restores no lost information. This worst-case bound depends on actual accumulation and reduction order. At n=2048 γₙ is about 1.22e−4. It is neither expected error nor a lower bound. Cancellation can make relative errors arbitrarily large for nearly zero components. Tensor arithmetic or subnormal flushing needs a separate model. See [NVIDIA dot-product discussion](https://docs.nvidia.com/cuda/floating-point/index.html).

**Independent acceptance.** Let R = AX−XΛ on the returned block with FP64 arithmetic. For each column compute ρᵢ = ||rᵢ||₂ and ηᵢ = ρᵢ / [(||A||₂+|λᵢ|)||xᵢ||₂], the standard-problem form of Duersch et al. Eq. 9. Use the known spectral maximum of the designed SPD problem. This differs from the tracker’s initial-block norm estimate. Scaling A and Λ by positive s multiplies ρ by s and leaves η invariant. The three inherited absolute gates remain binding. Their engineering origin is documented in [threshold study](NUMERICAL_THRESHOLD_JUSTIFICATION.md). η is explanatory here.

**Sensitivity.** For normalized x, expansion in the exact eigenbasis gives minⱼ |λⱼ−θ| ≤ ||Ax−θx||₂. This does not identify the requested index. Weyl bounds ordered eigenvalue changes by ||E||₂ for a single symmetric perturbation. Rounded products on changing blocks need not equal actions of one fixed symmetric perturbation. For orthonormal Ritz vectors V and diagonal Θ, project R onto the unwanted eigenbasis U₂. Entrywise (λⱼ−θᵢ)(U₂ᵀV)ⱼᵢ = (U₂ᵀR)ⱼᵢ. If every unwanted-to-Ritz separation is at least δ>0,

    ||sin Θ_angles||₂ ≤ ||U₂ᵀV||F ≤ ||R||F / δ.

Use the actual separation for this bound, not an unverified estimated gap. Validate orthogonality separately, use QR for the measured projector distance and recompute Ritz data before applying a bound to a repaired basis. A small backward error may still coexist with poor eigenspace accuracy. Compare full clusters, never column signs. Conditioning of A, conditioning of a working basis and boundary separation are distinct. Normal equations square basis conditioning. Loss of small Gram eigenvalues can alter SVQB drop decisions, contaminate locking or cause Cholesky failure.

## Implemented M3 and alternatives

Let Rw denote the actual internal residual and Rh the online FP64 recomputation on the same current first k pairs. Use h = maxᵢ ||Rhᵢ||₂, g = maxᵢ ||Rhᵢ−Rwᵢ||₂. The triangle inequality bounds the discrepancy in block maximum norms by g. If g ≥ h the bound no longer certifies even a positive lower estimate h−g for the working norm. This motivates a one-way switch. It does not prove that working precision is unsafe, and the block maximum can hide individual errors. Both diagnostics share X and λ and cannot detect convergence to a wrong eigenpair. The private validator never feeds this decision.

On gap crossing, native mixed stop or reaching half the total step budget, retain all b current columns, discard directions, locks and cached state, perform FP64 reduced QR and reject rank deficiency. Restart the untouched FP64 iteration from that span with exactly the remaining steps. The halfway guard is an equal budget reserve, a heuristic. One escalation maximum. This is a warm restart with fresh residuals and FP64 polishing, not a correction equation, seamless continuation or guaranteed refinement. Failure, NaN, rank loss, exceptions and exhausted recovery remain outcomes. Precision switching changes the iteration path and native norm estimate. M0/M1/M2 do not rescue failures. Measure the incremental QR, casts, checks, allocation, synchronization and all prior steps.

**Future controls, not implemented.** Compare an equal-step switch without g, a relative-residual switch around u32 using the initial tracker scale, a stagnation rule comparing reduction over the last block of steps with the measured noise g, and gap-based escalation. Estimate a spectral gap from Ritz values only when both sides are represented. An orthogonality alarm can use the public Frobenius limit on the requested block. Rank loss should discard dependent search directions or stop. For a reused product compare fresh FP64 AX to the propagated one, invalidate caches and rebuild before reuse. Compare restart versus reliable replacement without restarting only after verifying consistent Ritz, locks, P and W state. Never use reference vectors online.

## Safety map for pinned PyTorch

Locations in [vendor solver](ai_lobpcg/vendor/solver.py), identical installed SHA-256 a26a20a42eab31cf2fedbbe70a94bb90249941d50965c24348775df0a754bff2. n rows, b=13, active search width s≤3b, retained count c, k=8. FP64 base storage below in elements (multiply by eight bytes). A = experimental lower precision, B = conditional follow-up, C = retain FP64 outside M1, D = trusted. Dense matrix multiply cost counts a multiply and add as two operations.

| Class and lines | Operation, dimensions, cost and workspace | Risk, GPU behaviour and control |
|---|---|---|
| A 756–762, 778–781 | AX at initialization and residual, n×b, 2n²b or 2 nnz b, nb output | Narrow products, sparse gathers, initial host norm sync. FP32 copy and casts measured. Norm estimate can change stopping. |
| A 911,925 | A times initial X or S, n×s, 2n²s, ns | Larger product may amortize launch. FP32 inputs and arithmetic, promote result. No cache reuse in M2. |
| C 911–925 | SᵀAS, 2ns², s² result, symmetric eigensolve O(s³) | Keep final contraction and projected solve high. Small launches and synchronization. Low AS can break symmetry even with FP64 contraction. Preserve upstream triangular interpretation. |
| C 913–937 | Rotate X and construct P via projected basis, O(nsb+s³), O(nb+s²) | Tall-skinny updates. Reduced precision can destroy conjugacy. Rebuild at recovery. |
| C 778–812,814–845 | R and prefix flags, O(nb), nb plus b scalars | Subtraction and reductions, cancellation, ordered locking and host waits. Preserve tracker. A low product still limits R. |
| C 944–997 | B Gram, diagonal normalization, Cholesky and triangular solve, O(ns²+s³), s² | B=I. Small pivots and loss of definiteness. No low Cholesky in M2/M3. |
| C 999–1067,1068–1171 | SVQB, reorthogonalization and rank filtering, O(nb²+b³) per pass, O(nb+b²) | Norm checks synchronize. Squared conditioning and branch sensitivity. Keep high. |
| B 877,894 | iK times residual, problem dependent storage and cost | Basic method only. Ortho path 899–942 does not apply it. No preconditioner experiment silently added. |
| B 925–935 | Optional AS reuse for AX via projected coefficients, O(nsb), ns cache | Saves a product but can propagate low errors into subsequent residuals. Separate ablation. |
| D external study.validate | Original FP64 AX, QR and reference comparisons, O(n²k+nk²), nk scratch | Researcher CPU only, after host return. No agent or worker thresholds to change. |

The first ortho update at 912 stores local _E rather than assigning self.E there. Monitor the true current state as supplied. Do not repair this in one condition. M1 executes supported solver operations in FP32, including projected arithmetic, even where the table advises caution. Python scalar logic and final CPU checks retain their normal types.
