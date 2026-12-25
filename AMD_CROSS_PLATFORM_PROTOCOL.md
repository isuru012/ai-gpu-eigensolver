# AMD MI300X cross-platform protocol

Status: prepared for offline review and first-instance qualification. This is a new AMD protocol derived from the NVIDIA Stage H, I and J registrations. No cloud performance observations exist.

## Research question

Does a frozen precision policy discovered on an RTX 3060 Ti retain its numerical reliability and time-to-valid-solution advantage on an MI300X? Does replacing its hardware cost estimates with AMD measurements improve the same policy on AMD?

- H1. Numerical validity, convergence and speedup may transfer differently. Changes in operation order or library kernels can affect trajectories even when algorithm source, precision and problem are fixed.
- H2. Mature FP64 and different bandwidth/compute balance may shift the break-even point for FP32 products. Direction depends on workload layout, operator width and the observed FP64 finishing work.
- H3. Replacing NVIDIA operation costs with AMD operation costs may improve cost-family routing while holding the policy, work priors, numerical checks and test inputs fixed.

A platform comparison includes hardware, driver, numeric libraries, host and OS. The experiment cannot identify a hardware-only causal effect. It does not rerun AI searches or establish general superiority of either original feedback condition.

## Registration and invariants

Use the vendored PyTorch 2.11.0 LOBPCG source, its license and original SHA-256. Generate the same Stage H/I and Stage J policy wrappers. ROCm exposes HIP through the PyTorch `torch.cuda` interface. The Linux worker replaces the Windows named pipe, account launcher, ACL broker, Win32 process diagnostics and CUDA-only environment gate with a sequential subprocess, local file lock, explicit receipts and AMD checks. There are no agents on the AMD host. The researcher runs the trusted package as an unprivileged Linux user. This arrangement does not provide the Windows untrusted-code execution isolation model.

Unchanged: eight eigenpairs, width 13, 900 cumulative iterations, orthogonal method, tracker always active, no preconditioner, FP64 input/output, FP32 products only in the registered low phase, FP64 finishing and independent CPU FP64 validation. Native tolerances for Stage H/I/transfer are the exact archived values, including `2.7990545272823963e-10` for Fashion-2048 and `7.23078569344174e-11` for Fashion-8192. The inherited policy for new fixtures is `min(5e-9, 1e-7 / (2 ||A||₂ sqrt(1+1e-8)))`. This is a scale-aware rule for the native input tolerance. Independent validation remains mandatory.

| Independent quantity | Definition and criterion |
| --- | --- |
| Residual | maxᵢ ‖Axᵢ − λᵢxᵢ‖₂ ≤ 1e−7 |
| Eigenvalue error | maxᵢ absolute error against the ordered reference spectrum ≤ 1e−5 |
| Orthogonality | ‖XᵀX − I‖F ≤ 1e−8 |
| Backward error | ‖Axᵢ − λᵢxᵢ‖₂ / ((‖A‖₂ + abs(λᵢ)) ‖xᵢ‖₂), diagnostic |
| Eigenspace | ‖Q − U(UᵀQ)‖₂ for QR basis Q and reference basis U, diagnostic. Full rank is required. |
| Native stopping | At least 8 converged columns at termination. Padded columns may also converge. |

The absolute gates are inherited experimental requirements. Duersch et al. motivate backward error in Eq. (9), not these absolute gate values. The Stage H reference acceptance checks on CPU generation remain as recorded. [Duersch et al., 2018, Eq. (9), DOI 10.1137/17M1129830](https://arxiv.org/pdf/1704.07458).

The archive includes the Stage H manifest commitment, individual digests and numerical settings. Use exact byte-verified Stage H files when the research comparison requires identical matrices and reference arrays. Server-side regeneration uses the same recipes, sources, seeds and limits. LAPACK, BLAS and archive formatting can change the bytes. The output explicitly labels this mode as recipe matched. Any cross-platform results based on it must carry that qualification.

## Stages and budgets

Each batch has one warmup and three measured calls. Batch order rotates as registered within each stage. Keep incomplete and invalid attempts. There is a 1,200-second AMD batch wall-clock infrastructure cap. Resource stops and timeouts are reported separately from the solver's 900-step cap and numerical outcomes.

| Stage | Cases and methods | Batches | Calls | Measured |
| --- | --- | ---: | ---: | ---: |
| AMD H | Fashion-2048, Fashion-8192, 48×60 grid, thermal1, controlled dense 512. M0/F17/F25/M3d | 20 | 80 | 60 |
| AMD I | H except controlled512. M0/F25. Operation probes restricted to the warmup | 8 | 32 | 24 |
| Direct transfer | Six final Stage J nominations and M0 on Fashion-8192, 48×60 grid and thermal1, each with seeds 9921 and 9922. Original NVIDIA calibration copied unchanged. | 42 | 168 | 126 |
| AMD recalibration | Same labels, cases and seeds. Replace measured hardware costs only. | 42 | 168 | 126 |
| AMD extension | Two dense and two sparse sizes with M0/F25 | 8 | 32 | 24 |
| Maximum | Across separately registered runs | 120 | 480 | 360 |

The six nomination labels include duplicates and original solver fallbacks. Every label has its own recorded evaluation. The export requires the completed upstream Stage J ledger and final report. Run the registered NVIDIA CPU verification first. The AMD bundle contains six typed policies and cost profiles, with hashes of the registration, freeze, final report and holdout commitment. It excludes holdout inputs. AMD transfer uses the three registered Stage J development matrices and both original initialization seeds, which isolates transfer to new hardware on familiar workload types. It is not an unseen-input holdout. Any later use of the original Stage J holdout requires explicit release and a separate registration. The AMD larger workloads are a separate scaling extension, with their own locked definitions.

Stage I estimates hardware costs at real workload dimensions, using widths 8, 13 and 39. Record stream event and synchronized wall costs for block products and casts, residual monitoring with and without host reads, idle synchronization and QR/rank repair. Finishing phase time and step count come from existing solver traces. Instrumented warmups are excluded from headline timing. Recalibration replaces only hardware costs using medians from valid measured traces and Stage I probes. Keep predicted work priors and residual slope from the frozen NVIDIA profile. No target test solve or observed transfer finishing count enters its prediction. If any needed profile is missing or invalid, do not run the recalibration.

## Extension and resource gates

| Fixture | Mathematical construction | FP64 matrix | FP32 matrix values | Conservative free VRAM gate |
| --- | --- | ---: | ---: | ---: |
| Hadamard 16,384 | A = Q diag(d) Qᵀ, Qᵢⱼ = (−1)^popcount(i & j)/√n | 2 GiB | 1 GiB | ~6.1 GiB |
| Hadamard 32,768 | Same spectrum recipe and generator | 8 GiB | 4 GiB | ~18.1 GiB |
| Grid 512×640 | Five-point Dirichlet stencil, 327,680 rows and 1,636,096 nonzeros | ~37 MiB COO incl. 64-bit indices | ~6 MiB values plus indices | ~3.2 GiB |
| Grid 1,024×1,280 | Five-point Dirichlet stencil, 1,310,720 rows and 6,548,992 nonzeros | ~150 MiB COO incl. indices | ~25 MiB values plus indices | ~6.7 GiB |

Dense cases use equally spaced lowest eight eigenvalues on [0.25, 0.50], remaining spectrum on [0.52, 2], exact gap 0.02, and a chunked Walsh transform to construct the dense operator. Solver products remain ordinary dense matrix products. Grids use the exact sine spectrum and check for a cluster split at the eighth eigenpair. The initial seed is 8201 throughout H/I and extension. Grids can hit 900 steps at these dimensions. Such results are part of the experiment. The 32,768 case exceeds the RTX 8 GB capacity for FP64 plus FP32 inputs alone. The 16,384 case is sensitive to live free memory and workspace. They are capacity/scaling experiments on AMD and are not matched RTX speedup points.

Memory estimates are preflight gates, not peak measurements. They include two operator allowances, block workspace and 2 GiB reserve. The runner logs available and peak device memory and checks Linux available and cgroup host memory. The largest fixture requires approximately 34.1 GiB of free host memory to prepare and approximately 26.1 GiB to run; provision at least 64 GiB host RAM and 100 GiB free disk to leave room for data, package wheels, traces and backups. CPU references use SciPy dense or sparse methods for matched cases and analytic references for the extension. Public archives are downloaded to the server and digest checked. [Official Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist), [SuiteSparse Schmid/thermal1](https://sparse.tamu.edu/Schmid/thermal1).

## Measurement and interpretation

Retain synchronized solver seconds, upload-through-host-return seconds and time to valid solution (upload-through-return plus independent CPU validation). Stage I's probes are a separate diagnostic dataset. Existing staging/trace overhead is retained and documented; do not conflate a traced solver interval with a kernel-only interval. Speedup denominator is the same-platform M0 median for matching case and seed. Publish measured valid counts and all terminal statuses beside ratios. Report median/IQR across the three repetitions, per-case/seed native stopping and precision-phase counts, and paired per-fixture method differences. Aggregates use geometric means only over explicitly listed matched valid pairs; report the excluded cells and their outcomes. Repetition timings are technical replicates. Three workloads and two seeds are exploratory units.

Use Stage H to diagnose ordinary policy transfer and Stage I to relate costs to routing. Compare frozen direct and recalibrated labels on identical development inputs, reporting numerical changes and unchanged routes. Keep architecture peak figures separate from achieved performance. A dense n×n matrix times a narrow n×b block requires about 2n²b floating-point operations and reads at least 8n² bytes in FP64, giving an idealized input-only 0.25b flop/byte; sparse COO adds index traffic. Neither estimate predicts the cost of QR, reduced eigenproblems, launch latency, casts, transfer or convergence.

## Literature and contribution

- Higham and Mary survey mixed-precision mechanisms and algorithm-specific error/performance tradeoffs. The experiment measures a specific FP32 operator/FP64 finishing approach with independently gated validity. [Acta Numerica 31, pp. 347–414, DOI 10.1017/S0962492922000022](https://doi.org/10.1017/S0962492922000022)
- Kressner, Ma and Shao study a mixed-precision LOBPCG algorithm using a mixed-precision preconditioner. Here the precision change concerns operator products and the solver is unpreconditioned. [A mixed precision LOBPCG algorithm, arXiv:2302.12528](https://arxiv.org/abs/2302.12528)
- Use Roofline to frame measurement of narrow products, bandwidth and throughput. Treat empirical valid-solution timing as the experimental outcome. [Williams, Waterman and Patterson, DOI 10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
- AMD documents 192 GB HBM3 and a 5.3 TB/s theoretical maximum on full MI300X. PyTorch documents HIP through the `torch.cuda` API. These specifications establish compatibility targets, not measured performance. [MI300X datasheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf), [PyTorch HIP semantics](https://docs.pytorch.org/docs/main/notes/hip.html)

The contribution is an evidence-preserving transfer study of frozen, correctness-aware AI-discovered precision policies, with a separate hardware-cost-only recalibration control and independently validated time to solution. Performance or reliability advantages remain hypotheses until the AMD campaign is measured.

## Billing

40 planned hours from provider allocation, with 10 reserved. Priority: setup and inputs (6 h), H/I (8 h), frozen transfer (9 h), recalibration (8 h), extension (6 h), verification/backups (3 h). These are allocation ceilings, not wall-time predictions. The archived NVIDIA Stage H and I upload-through-return intervals sum to 54.72 s (80 calls) and 30.01 s (32 calls), respectively, including warmups. These omit process startup, fixture preparation and CPU validation, and do not estimate the AMD large cases. After AMD H/I, project each later stage from its observed per-batch wall time, including process overhead and CPU validation, and check the remaining clock before starting the next phase. At 120 batches the timeout-only upper bound is already 40 h before setup, so unmeasured performance cannot guarantee completion. Stop/defer later stages if early timings and backup overhead threaten the cap. Do not reserve an idle instance while awaiting NVIDIA Stage J. The provider states that powering off can continue billing; verify the current portal rate, expiry and deletion procedure before allocating. [AMD Developer Cloud FAQ](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
