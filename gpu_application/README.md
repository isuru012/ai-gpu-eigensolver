# Application LOBPCG benchmarks

## Sources and scope

| Matrix | Order / nonzeros | Catalog origin and evidence |
|---|---:|---|
| bcsstk25 | 15,439 / 252,241 | Stiffness of a 76-story skyscraper. Real symmetric and catalog SPD. Reported norm 1.06e15, minimum singular value 240 and condition number 4.41e12. Catalog numerical rank is 15,435 despite full structural rank. [HB record](https://sparse.tamu.edu/HB/bcsstk25) |
| thermal1 | 82,654 / 574,458 | Unstructured finite-element steady-state heat problem. Real symmetric and catalog SPD, with 249 structural blocks. [Schmid record](https://sparse.tamu.edu/Schmid/thermal1) |
| thermomech_TK | 102,158 / 711,558 | Temperature operator from a steel-cylinder thermomechanical FEM problem. Real symmetric and catalog SPD. The record distinguishes temperature TC/TK from deformation dM/dK. [Botonakis record](https://sparse.tamu.edu/Botonakis/thermomech_TK) |

These are standard Ax=λx tests. A structural vibration model requires a documented, compatible mass matrix M in Kx=λMx, with M-orthogonality and a generalized residual. The stiffness-only result cannot be interpreted as the physical vibration spectrum. Generalized thermal modes likewise require a compatible capacity matrix. Collection data are CC BY 4.0. Preserve source archives, headers, author attribution and checksums. The catalog currently announces a file-server outage. Use cached originals if available. The code logs missing inputs and never substitutes a synthetic operator. Actual file symmetry, scaling and positive-definiteness evidence remain pending until local CPU preparation. See [SuiteSparse license and attribution](https://sparse.tamu.edu/about) and [Davis and Hu (2011), ACM TOMS 38(1), Article 1](https://doi.org/10.1145/2049662.2049663).

The rotated control constructs Q diag(d) Qᵀ from Gaussian QR, seed 42. The first eight eigenvalues span [1,2] evenly and the remaining eigenvalues span [4,8]. The known gap 2 and fixed spectral norm isolate dense size and implementation behavior. This is a synthetic control.

For kernel PCA, sample a fixed permutation of Fashion-MNIST images, flatten and divide by 255. Let s be the median positive squared distance among the first 512 sampled images. Form Kᵢⱼ = exp(−‖xᵢ−xⱼ‖²/(2s)), and A = HKH with H = I−11ᵀ/n. Compute the eight largest eigenpairs. For feature-space covariance, eigenvalues are those of A divided by n. The bandwidth rule is an exploratory reproducible distance-scale choice, and 512 bounds its sampling cost while sharing bandwidth across the nested train cases. The held-out 8192 case uses the official test split. The optional 16384 training stress case uses a different sampling seed and is not held out. The predecessor Gaussian studies tested small eigenvalues of uncentered synthetic kernels. See [Xiao, Rasul and Vollgraf (2017), dataset description](https://arxiv.org/abs/1708.07747), [official download and MIT notice](https://github.com/zalandoresearch/fashion-mnist), and [Schölkopf, Smola and Müller (1998), §4 and the appendix on feature-space centering](https://alex.smola.org/papers/1998/SchSmoMul98.pdf).

HKH is PSD in exact arithmetic and has a constant null vector. The largest-end iteration targets positive modes, but projected computations and rank loss can still cause runtime failures. The default runs unshifted and qualification establishes compatibility empirically. If necessary study A+δI as a separate configuration. Choose a positive δ from a documented bound on the negative roundoff floor or a verified lower spectral bound, record it, subtract it from Ritz values, and validate on A. Such a shift preserves the exact eigenspaces but changes PyTorch's native normalization and can affect iteration. See [pinned PyTorch LOBPCG implementation](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py).

## Independent accuracy

Sparse references use CPU ARPACK shift-invert at zero for k+1 modes, direct SA to cross-check the lowest eigenvalue and LA for the spectral norm. Factor fill and convergence are unknown until preparation. Cross-check failure or unresolved cutoff blocks GPU use. SPD evidence from the implementation is numerical, not a formal certificate. Further qualify difficult cases with an independent sparse Cholesky/inertia method and convergence studies if ARPACK fails. Dense kernel references use CPU LAPACK EVR for k+1 top modes. The rotated reference follows construction. Record reference residuals and cutoff gap, and reject cutoffs within 100 times the larger of reference residual or machine epsilon times the norm. This conservative diagnostic guard is not an acceptance criterion for GPU pairs.

Keep raw-unit gates at max residual 1e−7, max sorted eigenvalue error 1e−5 and Frobenius orthogonality error 1e−8. Record per-pair residual, absolute eigenvalue error, backward error r/[(‖A‖₂+|λ|)‖x‖₂] and the sine of the largest principal angle. Backward and subspace values are diagnostics. A solved vector with small backward error can still be inaccurate in a tiny-gap or poorly scaled problem. For bcsstk25 the inherited absolute residual is below the scale u‖A‖₂ of FP64 rounding, so failure can reflect the accuracy policy as well as convergence. [Duersch et al., §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458) and [Knyazev, §§7 and 10](https://epubs.siam.org/doi/10.1137/S1064827500366124).

**Proposed separate policy for approval:** report a scale-controlled arm with A/‖A‖₂, validate against independent references in normalized and physical units, and retain raw-unit decisions separately. Set application tolerances before results are used for selection, using the error budget of the downstream modal or PCA application. In particular, report eigenvalue accuracy relative to the low modes and require a subspace budget justified by separation from the discarded modes. No universal numerical values have been established for these cases. This arm and diagonal shifts are not enabled.

## Stages and resources

Keep k=8 to match the established grid control and isolate scaling, rather than claim it is a physically prescribed mode count. Dimensions 2048, 4096 and 8192 double n and quadruple dense storage. The optional 16384 is a separate stress case. The pinned FP64 ortho control uses width k, tolerance 5e−9 and 900 steps. Screening checks 1.6k rounded up, derived tolerance min(5e−9, 1e−7/[2‖A‖₂ sqrt(1+1e−8)]) and doubling cap to 1800. These inherit the previous width and cap contrasts. The tolerance assumes a bounded native denominator in exact arithmetic. Native convergence and independent PASS are both required for a valid timing. See [Kressner, Ma and Shao, §5.4 and Fig. 4](https://arxiv.org/pdf/2302.12528).

Qualify control at seed 43, then screen with 47. Confirm the control and up to two valid candidates at seeds 54–55 with one warmup and three measurements per seed per candidate. Freeze a winner only when it and the control both pass all six confirmation measurements. Holdout uses separately supplied frozen settings, seed 43 for control qualification, then 61–62 for evaluation. These seeds are fixed before measurements, with paired prefixes across widths. Keep the three reserved cases and evaluation feedback out of future agent tuning. The configuration is public within the project, so enforce isolation by withholding holdout execution and results. Per development case the upper bound is 23 measured or qualification attempts and three warmups. The six core development cases give 138 such attempts and 18 warmups. Each held-out case adds up to 13 measurements/qualification attempts and two warmups. Profiling is separate.

| Size or family | GPU preflight MiB | Host preflight MiB |
|---|---:|---:|
| Sparse candidate range | 549–732 | 589–786 |
| Dense 2048 | 549 | 768 |
| Dense 4096 | 649 | 1536 |
| Dense 8192 | 1041 | 4608 |
| Dense 16384 | 2593 | 16896 |

These round up model estimates with 512 MiB device reserve. Sparse factorization can exceed the host allowance. Monitor Windows process memory during CPU preparation, particularly shift-invert. The largest dense case needs 2 GiB for one FP64 matrix and may be limited by CPU reference memory or time before GPU storage. Start with one 2048 workload and one available sparse qualification. If all 201 core attempts average 5–60 seconds each, GPU-stage wall time would be about 17 minutes to 3.4 hours plus CPU references, telemetry, disk overhead and profiling. These are scenarios, not measurements. Dense QR and EVR scale cubically and reference builds can dominate. Budget at least 2 GiB for core fixtures and eigenpairs, 3 GiB more for the optional case, and separate space for profiler traces and backups.

Profile dense GEMM and Rayleigh–Ritz separately from sparse COO multiplication. Check launches, reductions, projected eigensolves, synchronization, and temporary allocations before proposing changes. At the PyTorch level, examine repeated conversions and allocation reuse. Custom sparse layout kernels or fused reductions are a separate implementation study. Lower precision could accelerate dense products or preconditioning but must retain high-precision independent checks and be evaluated as a separately controlled numerical variant, especially when gaps are small. See [Kressner et al., §§3–5](https://arxiv.org/pdf/2302.12528). Freeze tuned parameters before measuring implementation gains.

## PowerShell from repository root

Download each needed Matrix Market archive once via its catalog record when available, preserve its header and extract the named .mtx into artifacts/application-inputs. Save the two original Fashion-MNIST gzip image files there using the official repository's data/fashion directory. The loader checks official image MD5 and records SHA-256. Preserve the input files with the run backup.

    $Python = '.\.venv\Scripts\python.exe'
    & $Python -m gpu_application.run --plan
    $Case = 'fashion2048'
    $Run = 'artifacts/gpu-application/' + $Case + '-' + [guid]::NewGuid().ToString('N')
    & $Python -m gpu_application.run --case $Case --mode prepare $Run
    & $Python -m gpu_application.run --case $Case --mode qualify $Run --resume
    & $Python -m gpu_application.run --case $Case --mode tune $Run --resume
    & $Python -m gpu_application.run --case $Case --mode profile $Run --resume
    & $Python -m gpu_application.run --case $Case --mode verify $Run

Repeat with a fresh directory per case. Profiling includes operation tables and a CUDA trace. Its timing includes profiler overhead and is excluded from ranking. Inspect recorded validation before interpreting any timing. Failed or skipped GPU slots are retained; use a fresh directory for a planned repeat of a finished slot. Interrupted slots resume under new attempt IDs. Ctrl+C or a STOP file requests interruption. A CPU reference or CUDA call can delay return. From a monitoring terminal with the same Run value:

    nvidia-smi -l 2
    Get-ChildItem -LiteralPath $Run -Filter 'attempt-*.json' | Sort-Object LastWriteTime -Descending | Select-Object -First 3 | Get-Content
    New-Item -ItemType File -Path (Join-Path $Run 'STOP') -Force

After exit, clear STOP if present and repeat the same command with --resume. Resume checks commit, source, configuration and CUDA environment identity. For heldout, supply a previously frozen candidate ID and use a fresh output directory, for example after choosing padded in a training comparison:

    $Final = 'artifacts/gpu-application/fashion8192-' + [guid]::NewGuid().ToString('N')
    & $Python -m gpu_application.run --case fashion8192 --mode heldout --candidate padded $Final
    & $Python -m gpu_application.run --case fashion8192 --mode verify $Final

Back up original sources and the entire output directory locally. Keep reference fixtures, failed and successful exports, checkpoint JSON, JSONL/CSV, selection, trace and manifest together. The verifier streams file checksums and reruns CPU acceptance on available eigenpairs. Large artifacts are intentionally outside the proposed commit.
