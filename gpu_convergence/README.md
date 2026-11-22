# LOBPCG convergence investigation

Prepared on `experiments/gpu-scaling`. Historical experiments remain in their existing directories. The tagged small baseline at `22daaf5` and the archived 300-step scaling experiments are the controls. This package runs one untimed diagnostic per invocation and reads the archived operator and initial block by checksum. It does not edit the performance runner or PyTorch solver.

## What the archived attempts establish

All 30 measured attempts returned at 300 iterations. All failed the independent absolute residual limit of `1e-7`, and all met the orthogonality limit. The two smaller Gaussian cases also failed the absolute eigenvalue limit. These statements were checked against the stored arrays and archived reference spectra on the CPU.

| Archived workload | Native prefix at 300 | Worst absolute residual | Reference gap at the requested cut |
|---|---:|---:|---:|
| Gaussian 1,024, $k=5$ | 0/5 | 9.976e-4 | 6.561e-8 |
| Gaussian 2,048, $k=10$ | 0/10 | 6.615e-4 | 1.476e-8 |
| Gaussian 4,096, $k=20$ | 0/20 | 6.062e-4 | 7.324e-10 |
| Grid 48 × 60, $k=8$ | 7/8 | 6.767e-6 | 1.084e-3 |
| Grid 64 × 80, $k=8$ | 5/8 | 4.544e-6 | 6.455e-4 |
| Grid 128 × 128, $k=16$ | 9/16 | 1.080e-4 | 0 |

**Gaussian.** The archived spectral norms range from about 552 to 2,205, while the smallest reference eigenvalues decrease from `2.740e-6` to `7.917e-9`. The native tolerance exceeds a sufficient bound for the absolute residual gate; the measured runs did not satisfy even the native test. The small low-end gaps and broad spectrum motivate measuring whether the unconverged Ritz values and residuals are still changing beyond 300. The endpoints alone cannot establish a plateau, a numerical breakdown, or how many more iterations would be required.

**Laplacian.** The unscaled five-point operators have norms close to 8. The archives show partial native convergence, with later requested modes still unresolved at the cap. No memory-related failure was observed. On a square grid, interchanging mode indices leaves the eigenvalue unchanged. Ranks 16 and 17 have analytic modes $(1,5)$ and $(5,1)$, both at about `0.01540198933`. The gap after rank 17 is about `0.00177882921`. The requested rank-16 span contains the first 15 modes and one direction in this two-dimensional eigenspace. That last direction has no unique eigenvector or unique rank-16 invariant subspace. Comparing columns or comparing against one arbitrary rank-16 reference can penalize an exact solution. At this split, report how far the returned span falls outside the enclosing 17-dimensional eigenspace and how much of the strictly lower 15-dimensional space it misses. With the entire cluster requested, compare equal-dimensional spaces via the sine of their largest principal angle. These checks are diagnostic and introduce no acceptance gate. [Knyazev (2001), §10](https://epubs.siam.org/doi/10.1137/S1064827500366124)

## Gaussian comparison with the published experiment

| Item | Kressner, Ma and Shao | Local experiment |
|---|---|---|
| Target and block | Smallest eigenvalues, $k=5n/1024$ and block $8n/1024$ | Same for $n=1024,2048,4096$. The published 8,192 case was omitted. |
| Matrix construction | $K_{ij}=\exp(-\lVert x_i-x_j\rVert_2^2/2)$ for uniform LAPACK XLARNV feature vectors $x_i\in\mathbb R^n$ | Same unshifted formula and bandwidth. Eight features per point using NumPy uniform draws on $[0,1)$ with seed 42. The random point sets and resulting spectra differ. |
| Starting block | Uses padded starting blocks. The mixed-precision variant obtains a guess from a preliminary FP32 solve. | One seeded standard-normal FP64 block per case, reused in all repeats. |
| Solver and preconditioner | Compares three Cholesky-preconditioned variants, including FP64, lower-precision preconditioning, and mixed-precision orthogonalization. Table 1 lists MAGMA for the dense GPU operations. | PyTorch 2.11.0+cu126 `ortho` on a Windows RTX 3060 Ti, FP64 without preconditioning. |
| Stopping and reporting | §5.1 uses the Eq. (8) norm-scaled criterion with tolerance `1e-12` and a Gaussian-probe norm estimate. Fig. 4 reports relative times. The cited sections do not establish a matching 300-step cap or identical seed/repetition schedule. | Native `5e-9` with PyTorch's starting-block norm estimate, 300 steps, two warm-ups and five measurements. Independent absolute-residual, eigenvalue and orthogonality gates and separately reported backward error. |

The local study adopts the kernel formula, spectral end and first three size/block pairs. It tests a different numerical and software setup. [Kressner et al., §5 and §5.1, Table 1 and Eq. (8)](https://arxiv.org/pdf/2302.12528#page=12) · [§5.4](https://arxiv.org/pdf/2302.12528#page=14) · [Fig. 4](https://arxiv.org/pdf/2302.12528#page=15)

## Metrics and source evidence

- **Absolute residual** is $\lVert Ax_i-\lambda_i x_i\rVert_2$. The final independent check uses $10^{-7}$ and recomputes on the archived CPU operator. **Backward error** is this residual divided by $(\lVert A\rVert_2+\lvert\lambda_i\rvert)\lVert x_i\rVert_2$ for $B=I$. It has no acceptance limit. PyTorch's native quotient uses its estimate from the starting block, and its convergence flag counts a consecutive prefix. The native flag and final validation are recorded separately. [Duersch et al. (2018), §4.3, Eqs. (7)–(9)](https://arxiv.org/pdf/1704.07458#page=11) · [PyTorch 2.11.0 source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L756-L824)
- **Eigenvalue accuracy** is the maximum sorted absolute error to the requested reference values, with limit $10^{-5}$. **Orthogonality** is $\lVert X^TX-I\rVert_F$, with limit $10^{-8}$. Good eigenvalues or orthogonality can coexist with large eigenpair residuals. **Subspace accuracy** measures projection error between spans and is interpreted at the cluster level as above. The grid diagnostics use analytic sine vectors. Gaussian archives contain a CPU reference spectrum but no reference vectors, so Gaussian subspace error is not evaluated here. [Knyazev (2001), §§7 and 10](https://epubs.siam.org/doi/10.1137/S1064827500366124)
- Knyazev discusses preconditioned-residual stopping after Algorithm 4.1 and illustrates the five-point grid in §5, Example 5.1. Knyazev and Neymeyr describe preconditioned residual norms after Algorithms 3.1–3.2, connect spectral gaps and preconditioning quality in §4, Theorem 4.1 and Eqs. (4.1)–(4.2), and test symmetric multigrid V-cycles in the generalized finite-element Laplacian example in §5. Their theoretical gap dependence motivates diagnostics and does not give a stopping cap for these runs. [Knyazev (2001), full text](https://www.researchgate.net/publication/2434555_Toward_the_Optimal_Preconditioned_Eigensolver_Locally_Optimal_Block_Preconditioned_Conjugate_Gradient_Method) · [Knyazev and Neymeyr (2003), §§3–5](https://etna.ricam.oeaw.ac.at/vol.15.2003/pp38-55.dir/pp38-55.pdf)
- Duersch et al. address ill-conditioned bases in §4.1 and scale-aware stopping in §4.3. Nottoli et al. discuss the gap beyond the search block in §2, consecutive locking in §3.1.3, stable orthogonalization in §3.2, and application-specific preconditioning in §4.4. These motivate logging the active convergence prefix and testing a preconditioner separately from stopping and basis selection. [Duersch et al., §§4.1 and 4.3](https://arxiv.org/pdf/1704.07458) · [Nottoli et al. (2023), §§2, 3.1.3, 3.2 and 4.4](https://link.springer.com/article/10.1007/s00214-023-03010-y)

No uploaded PDFs were visible in the current chat or checkout. This review uses public author and publisher copies.

## Controlled manual experiments

| Experiment | Deliberate change | Question |
|---|---|---|
| `gaussian-trace`, `grid-trace` | Measurement only. Gaussian 1,024 and rectangular grid 48 × 60 use the archived FP64 start, `ortho`, native `5e-9`, and 300-step cap. | Where do the individual Ritz values and residuals stop improving within the original budget? |
| `gaussian-cap900`, `grid-cap900` | Stopping budget only. Each replays the corresponding trace with a cap of 900. | Do the traces continue improving past 300 and cross the existing gates? The provisional 3× cap is a bounded probe, with no convergence guarantee. |
| `square-cluster17` | Target and block width. Keep the archived first 16 columns and append one new seeded column. Retain the 300-step cap. | Can the solve recover the complete boundary cluster? This comparison changes both target and block width. |
| `grid-basic-control` | Algorithm variant. Select upstream `method="basic"`, unpreconditioned, at 300 steps. | Baseline for isolating the following preconditioner. Record any breakdown. |
| `grid-basic-neumann` | Algorithm changes through preconditioned search directions. Same `basic` method, input, cap and gates as its paired control. | Does the fixed SPD polynomial improve the residual trajectory at matched iterations? |

The paired grid variant uses $T=\frac18\sum_{j=0}^{3}(I-A/8)^j$. For this SPD grid with eigenvalues in $(0,8)$, the polynomial is positive and the eigenvalues of $TA$ are $1-(1-\lambda/8)^4$. This is a modest approximate inverse that stays sparse and holds the problem and acceptance rules fixed. A diagonal Jacobi preconditioner on this stencil would be a scalar multiple of the identity. PyTorch 2.11.0 applies `iK` in `_update_basic`, while its `_update_ortho` path does not apply it. Comparing the two `basic` runs isolates the preconditioner. Using the unpreconditioned `ortho` run as the sole control would confound that comparison. This polynomial is a local test. A symmetric V-cycle or a Gaussian Cholesky-based preconditioner would require a compatible backend and a separate matched-control experiment. [Pinned PyTorch solver source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L857-L943)

## Instrumentation and commands

The read-only tracker records iteration 1, every tenth update and normal termination. For each sampled Ritz slot, it stores the Ritz value, the 2-norm of the solver's already-computed residual column, the native quotient, whether it is below tolerance and whether it is in the converged prefix. Slots are Ritz ranks at that sample. Their identities can change within a cluster. The tracker uses a preallocated CUDA buffer and performs one reduction over the existing residual block per sample. It does not run another matrix multiply, call `.cpu()` or `.item()` in the callback, or add per-sample fences. Transfer the trace to host in bulk after the solve, then independently validate the final exported eigenpairs on the CPU. The additional device work can perturb execution, so the standalone runner publishes no solver timings and its outputs stay separate from performance results.

From the repository root in PowerShell, preview a configuration without importing PyTorch or running a solve:

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m gpu_convergence.run --experiment gaussian-cap900 --estimate
```

Run the controls first, followed by their paired variants. Each command creates a new directory under `artifacts/gpu-convergence/`. The wrapper reads the input archives listed in `experiments.json`.

```powershell
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment gaussian-trace
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment gaussian-cap900
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment grid-trace
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment grid-cap900
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment square-cluster17
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment grid-basic-control
& .\gpu_convergence\Run-Diagnostic.ps1 -Experiment grid-basic-neumann
```

Review `history.json` and `result.json`. Exit 1 indicates nonconvergence or independent validation failure after a completed solve. Exit 2 indicates an error, unavailable trace or resource skip. Save the failure logs alongside successful results. No GPU diagnostic was run during preparation.

## Archive and review scope

`git ls-files` found no tracked files under `artifacts/gpu-manual/` or `performance_runs/`. Keep both archives locally. For a separate results review, the compact `run.json`, `attempts.jsonl`, and `summary.json` files are the priority for Git because they record provenance, each success or failure, and checksums. Keep the NPZ fixtures and eigenvectors in durable external research storage linked by those hashes. The manual archive already contains about 177 MiB of NPZ data. The convergence code and tests can be reviewed independently of the generated results.
