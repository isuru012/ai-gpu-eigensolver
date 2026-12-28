# Stage K — scalable, hardware-aware LOBPCG

Status: prospective and CPU-tested. GPU compatibility and the runtime budget require manual qualification. Phase 1–3, Stage J and the AMD branch remain separate.

## Questions and controls

Compare matched policies across the RTX 3060 Ti and RTX 3090 at identical inputs, FP64 acceptance gates and solver settings. The contrast encompasses host, driver, library and GPU differences. At larger dimensions compare within the RTX 3090. Primary outcome is median time to a valid result, including upload, synchronized solver, host return and independent CPU validation. Also report solver-only and upload-through-return, peak allocation and reservation, validation failure, nonconvergence and infrastructure failure. A failed solve receives no valid time. Report counts beside ratios.

Use M0, fixed F17 and F25, the registered dense-at-least-4096 size rule, and all six Stage J labels on their three original matched development operators and archived starts. Direct transfer retains their original cost profiles and exact 8/13 block guard. The new policy and generalized fixed comparisons beyond that shape are separate Stage K experiments. Policy generation uses trusted bounded templates. No new AI search budget is included. Frozen nominees test transfer of existing AI-derived policies. An equal-budget prospective AI-versus-deterministic comparison would need a distinct registered experiment and fresh evaluation inputs; these results cannot isolate a causal AI effect.

## Workloads and budgets

| Phase | Dimension / matrix | Target | Width plan |
| --- | --- | --- | --- |
| Qualification | 512, then 8192 | 8 | 13 |
| Matched | Fashion-8192, 48×60 Dirichlet grid, thermal1 | 8 | 13 |
| Development | 2048 local and 8192 cloud, controlled dense | 8 | 13 |
| Fresh dense assessment | 8192, 16384; 32768 conditional | 8, 16, 32 | At fixed k vary b = k+5, ceil(1.5k), 2k where distinct |
| Fresh sparse | BMW7st_1 and audikw_1 | 8, then 16 and 32 after reference and solver qualification | k+5 initially |

Use orientation/initial seed pairs 10300/10301 for qualification, 10400/10401 for development, and 20400/20401 for fresh evaluation. In each dense width or k comparison retain the same matrix and use nested initial blocks by drawing 64 columns and taking a prefix for all registered widths. Dimension, k and width are experimental scaling choices. Do not run the full Cartesian design in the first rental. Use one warmup plus three measured calls per method and fixture. Qualification order is 512 then 8192. Begin only the 16384 qualification after both pass; 32768 additionally needs live memory and an observed budget projection. The hard cap of 900 solver iterations remains.

Dense A = Q diag(d) Qᵀ with Walsh–Hadamard Q, a seeded permutation of its rows, fixed d across k, and positive boundary gaps at 8, 16 and 32. Fill disk-mapped tiles using the Walsh transform of d and the pairwise XOR of row indices. Generate only the needed exact reference columns. The sparse references use two CPU ARPACK runs, largest algebraic and largest magnitude, and must meet residual/orthogonality and separation checks. Specific source archives need verified SHA-256 values before import. No sparsification, densification, or preconditioner changes. [BMW7st_1 and audikw_1 catalogue](https://sparse.tamu.edu/GHS_psdef)

The strict acceptance gates remain absolute residual 1e-7, absolute Ritz-value error 1e-5 and Frobenius orthogonality 1e-8, full rank and native k convergence. Log Duersch normalized backward error and QR-projected subspace error separately. The application native tolerance remains min(5e-9, 1e-7/(2‖A‖₂ sqrt(1+1e-8))). [Duersch et al., Eq. (9), DOI 10.1137/17M1129830](https://arxiv.org/pdf/1704.07458)

## Model and scientific interpretation

Use development M0 traces to estimate FP64 time per step and the typical residual contraction. F17 supplies observed finishing work for the development entry prior; a separate warmup probe measures operator cast and an FP64 monitoring proxy. Entry compares the predicted mixed route cost with FP64 and checks available memory. Every five mixed steps, the online model combines the per-pair observed log slope with a frozen FP64 prior and estimates the work to the native tolerance proxy. Continue only if projected finishing savings repay the next mixed interval and monitor. Residual-gap and FP64 reserve safeguards remain. The iteration estimate is heuristic, not a convergence bound; evaluate predicted and observed finishing work separately. The initial route and generated payload setup are outside solver-only time. In-solver monitoring and restarts are charged. Probe time is recorded separately and should be included in deployment amortization analysis.

Compare FP64, fixed and adaptive routes without changing the reference problem. Kressner et al. use a reduced-precision preconditioner; Stage K changes operator products instead. Higham and Mary explain why mixed-precision savings and rounding must be assessed jointly. Use narrow product traffic and measured timing as explanatory evidence; do not equate theoretical peak performance with achieved speed. [Kressner, Ma and Shao](https://arxiv.org/abs/2302.12528) · [Higham and Mary, DOI 10.1017/S0962492922000022](https://doi.org/10.1017/S0962492922000022)

Memory includes FP64 matrix, FP32 copy, a 32-block workspace allowance and 2 GiB reserve. Dense FP64/FP32 matrices alone are 0.5/0.25 GiB at 8192, 2/1 at 16384, and 8/4 at 32768. At 32768 and b=64 the estimate is 14.5 GiB. This is a launch gate, not a measured peak. Use at least 64 GiB host RAM for 32768 and the largest sparse reference work, and 80 GiB scratch disk or more for multiple dense fixtures. Reserve the final hour of the five-hour rental for verification, checkpoint transfer and provider shutdown. Fit the remaining budget to observed *batch wall time* including CPU validation, then cap new batches at the earlier cutoff. No provider price or runtime speedup is assumed.
