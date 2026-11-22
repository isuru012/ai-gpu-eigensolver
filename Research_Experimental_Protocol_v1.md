# Research Experimental Protocol v1

**Draft, 2026-11-22.** Establish an unoptimized CUDA LOBPCG correctness baseline. Freeze the numerical settings and archive input arrays before comparing solvers. The settings below preserve the existing CPU pilot as a historical experiment.

## Inputs and solver settings

- Solve the real standard symmetric eigenproblem $Ax_i=\lambda_i x_i$ with $B=I$. Request the three smallest eigenpairs using a block of three in float64. Use no preconditioner or constraints.
- Use the four existing $100\times100$ matrices. Separated is diagonal with entries 1 through 100. Clustered replaces the first five diagonal entries with $1+j\,10^{-5}$ for $j=0,\ldots,4$. Rotated applies an orthogonal similarity transform to the separated spectrum using QR and matrix seed 42. Laplacian is the unscaled Dirichlet 1D tridiagonal with diagonal 2 and off-diagonals −1.
- For each matrix, use initialization seeds 42, 43 and 44. Archive the actual FP64 matrix and initial block so that QR and BLAS differences across machines cannot change the inputs used for comparison. Keep the sparse cases sparse during the solve and use the dense format for rotated.
- The CPU pilot uses SciPy 1.15.3 with absolute column-residual tolerance `1e-7` and `maxiter=300`. Its clustered seed 43 result is **FAIL**. The returned maximum absolute residual is `1.7236920096300278e-7`, the maximum backward error is `1.7066254141556548e-9`, and SciPy recorded two convergence warnings. Preserve the [pilot CSV](results/cpu_lobpcg_pilot_2026-11-21.csv), [diagnostic CSV](results/cpu_lobpcg_backward_error.csv), and [iteration history](results/cpu_lobpcg_clustered_seed43_history.csv).
- The CUDA baseline uses upstream PyTorch 2.11.0+cu126 with `method="ortho"`, `niter=300`, and a **provisional native** `tol=1e-7`. PyTorch tests

  $$
  \frac{\lVert Ax_i-\lambda_i x_i\rVert_2}{(\widehat a+\lvert\lambda_i\rvert)\lVert x_i\rVert_2}<\mathtt{tol},
  \qquad \widehat a=\frac{\|AX_0\|_F}{\|X_0\|_F}.
  $$

  Here $X_0$ is the supplied initial block and the estimate for $B=I$ is 1. PyTorch counts consecutively converged pairs from the smallest Ritz value and its iteration count includes the first update. The native tolerance is dimensionless and uses a block norm estimate. Record its convergence separately from the independent decision. [PyTorch 2.11.0 implementation](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L756-L824)

## Independent validation and acceptance

Recompute metrics on the CPU from archived input arrays and exported pairs. Sort values in ascending order and reorder vectors with them. Require three finite float64 eigenvalues and three matching finite float64 column vectors. Compare against the first three eigenvalues from a dense symmetric eigendecomposition. A finite metric must satisfy its limit inclusively.

| Metric | Definition | Proposed treatment in v1 and evidence |
|---|---|---|
| Absolute residual | $r_i=\lVert Ax_i-\lambda_i x_i\rVert_2$ | Require $\max_i r_i\le10^{-7}$. **Provisional**, inherited from the CPU pilot. |
| Absolute eigenvalue error | $e_i=\lvert\lambda_i-\lambda_i^{\rm ref}\rvert$ | Require $\max_i e_i\le10^{-5}$. **Provisional**, inherited from the CPU pilot. |
| Orthogonality error | $\lVert X^T X-I\rVert_F$, with raw returned columns in $X$ | Require at most $10^{-8}$. **Provisional**, inherited from the CPU pilot. |
| Backward error | $\eta_i=r_i/[(\lVert A\rVert_2+\lvert\lambda_i\rvert)\lVert x_i\rVert_2]$ | Report each value and the maximum. **Acceptance limit unresolved.** Duersch et al., §4.3, Eq. (9) with $B=I$. |
| Subspace error and gap | $\lVert(I-UU^T)Q\rVert_2=\sin\theta_{\max}$, with orthonormal bases $U$ for the reference space and $Q$ for the returned space. Also report $\lambda^{\rm ref}_{k+1}-\lambda^{\rm ref}_k$. | Report for full-rank returned blocks. **Acceptance limit unresolved.** Knyazev, §10, compares computed and exact invariant subspaces by angle. Interpret the angle in light of the spectral gap. |

For these small matrices, use the largest singular value for $\lVert A\rVert_2$. The separated, clustered and rotated spectra give 100 in exact arithmetic. The Laplacian gives $4\cos^2(\pi/202)\approx3.999032564584$. Keep $r_i$ distinct from Knyazev’s vector-normalized residual $r_i/\lVert x_i\rVert_2$ and the eigenvalue-relative residual $r_i/(\lvert\lambda_i\rvert\lVert x_i\rVert_2)$ in Duersch et al., Eq. (7). The latter can become unusable near zero. [Knyazev (2001), §7](https://citeseerx.ist.psu.edu/document?doi=aaafd3e16d75ed0c06fb2a2fd1a0a26a396ce263&repid=rep1&type=pdf) · [Duersch et al. (2018), §4.3, Eqs. (7)–(9)](https://arxiv.org/pdf/1704.07458#page=11)

The v1 output reports an independent PASS only if all three inherited gates pass. Preserve warnings, native convergence, iteration count, validation failures, and infrastructure errors for every attempted case. A native convergence flag never determines the independent outcome.

## Local Windows confirmation profile

Use the existing Windows CUDA wheel on the RTX 3060 Ti and retain the original native `tol=1e-7` run alongside the confirmation run. For the confirmation, use an unchanged upstream solver with a distinct native `tol=4e-10`. Derive this setting before executing the new profile. For this suite, $\lVert A\rVert_2\le100$ in exact arithmetic, $\widehat a\le\lVert A\rVert_2$, and each Ritz value has $\lvert\lambda_i\rvert\le\lVert A\rVert_2$. A returned block that meets the existing Frobenius orthogonality gate has $\lVert x_i\rVert_2\le\sqrt{1+10^{-8}}$. Relative to the native quotient, an absolute residual of at most $10^{-7}$ therefore follows in exact arithmetic when a pair meets a native tolerance bounded by

$$
\frac{10^{-7}}{2\cdot100\sqrt{1+10^{-8}}}\approx 4.999999975\times10^{-10}.
$$

Round downward to one significant figure for headroom. This argument motivates the solver input for this suite. Finite arithmetic, native locking, and an exhausted iteration budget still require independent validation of the returned block. The cap stays at 300, the three independent gates are identical across runs, and the Eq. (9) and subspace thresholds remain unresolved. No claim of a general threshold follows from this setting. [Confirmation profile](gpu_baseline/accuracy_profile.json) · [PyTorch 2.11.0 implementation](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L756-L824) · [Duersch et al. (2018), §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458#page=11)

## Criteria for a future comparison

- Pre-register a dimensionless tolerance for Eq. (9) based on application error needs and attainable floating-point accuracy. Require every requested pair in the returned block to meet it simultaneously, including after any final Rayleigh–Ritz step. Keep absolute residual, eigenvalue, and orthogonality checks available as guardrails. The cited papers do not establish numerical limits for these four matrices. [Duersch et al. (2018), §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458#page=11)
- The clustered case requests three of five closely spaced eigenvalues. Establish an accuracy requirement for the requested subspace at this boundary before assigning an angle limit. Report the gap. Any future experiment on block padding or locking should document it as a separate factor with the same input blocks and fixed acceptance rules. [Knyazev (2001), §10](https://epubs.siam.org/doi/10.1137/S1064827500366124) · [Nottoli et al. (2023), §§2 and 3.1.3](https://link.springer.com/article/10.1007/s00214-023-03010-y)
- Nottoli et al. use both RMS residual and maximum absolute residual component in their application tests, with different thresholds in full CI and SCF. Those examples motivate reporting complementary checks and setting limits from the use case. The pilot's maximum of per-pair Euclidean norms is a different statistic from a maximum residual component. [Nottoli et al. (2023), §§4.1–4.2](https://link.springer.com/article/10.1007/s00214-023-03010-y)

## Measurement and provenance

The initial 12-case run is a correctness baseline with one measured call per input and zero warm-ups. Synchronized solver wall time begins after input placement and ends after queued solver work completes. It includes the lightweight iteration tracker and excludes fixture generation, transfer, export and CPU validation. The CUDA allocator's allocated and reserved peaks include case input storage and may include caching from earlier cases. Separately capture the device-wide memory report and describe any competing workloads. Save matrix and input digests, solver and library versions, build configuration, GPU UUID and model, driver, CUDA build and toolkit versions where available, precision, warnings, native steps and status, and independent outcomes.

**Unresolved before performance claims:** warm-ups and repetition counts, representative larger workloads, GPU allocation and clock policy, and a comparison at matched achieved accuracy. These 100 × 100 single-call runs characterize correctness and pipeline operation. A comparison of SciPy CPU and PyTorch CUDA also changes the solver implementation and native stopping rule.

## Source provenance

The uploaded PDFs were unavailable in this chat and workspace. This draft uses the verified public author and publisher material.

- A. V. Knyazev (2001), *Toward the Optimal Preconditioned Eigensolver: Locally Optimal Block Preconditioned Conjugate Gradient Method*, SIAM J. Sci. Comput. 23(2), 517–541, §§7 and 10. [Publisher record](https://epubs.siam.org/doi/10.1137/S1064827500366124) · [Public full text](https://citeseerx.ist.psu.edu/document?doi=aaafd3e16d75ed0c06fb2a2fd1a0a26a396ce263&repid=rep1&type=pdf)
- J. A. Duersch, M. Shao, C. Yang, and M. Gu (2018), *A Robust and Efficient Implementation of LOBPCG*, SIAM J. Sci. Comput. 40(5), C655–C676, §4.3, Eqs. (7)–(9). [Publisher record](https://epubs.siam.org/doi/10.1137/17M1129830) · [Author manuscript](https://arxiv.org/pdf/1704.07458#page=11)
- T. Nottoli, I. Giannì, A. Levitt, and F. Lipparini (2023), *A robust, open-source implementation of the locally optimal block preconditioned conjugate gradient for large eigenvalue problems in quantum chemistry*, Theor. Chem. Acc. 142, 69, §§2, 3.1.3 and 4.1–4.2. [Publisher full text](https://link.springer.com/article/10.1007/s00214-023-03010-y)
