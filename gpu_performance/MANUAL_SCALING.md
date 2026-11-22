# Manual GPU scaling on the RTX 3060 Ti

The two opt-in configurations extend the completed pilot. Both inherit its FP64 CUDA solver, matrix seed 42, initialization seed 43, native tolerance `5e-9`, 300 iterations, two warm-ups and five measured repetitions. The solver requests the smallest eigenpairs with `torch.lobpcg(method="ortho")`, no preconditioner and $B=I$. Both profiles retain the independent absolute-residual limit `1e-7`, absolute eigenvalue limit `1e-5`, and Frobenius orthogonality limit `1e-8`. The runner reports Duersch backward error per pair and preserves failed attempts. [Shared settings](pilot.json) · [Unchanged acceptance gates](../gpu_baseline/benchmark.json) · [Duersch et al. (2018), §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458#page=11)

## Matrix choices and estimates

| Configuration and case | Dimension | Requested / block | GPU matrix + workspace model, MiB | Preflight with reserve, MiB | Host model, MiB |
|---|---:|---:|---:|---:|---:|
| Gaussian `gaussian-1024-k5` | 1,024 | 5 / 8 | 8.00 + 1.30 | 265.30 | 33.30 |
| Gaussian `gaussian-2048-k10` | 2,048 | 10 / 16 | 32.00 + 5.21 | 293.21 | 133.21 |
| Gaussian `gaussian-4096-k20` | 4,096 | 20 / 32 | 128.00 + 20.84 | 404.84 | 532.84 |
| Laplacian `grid-48x60-k8` | 2,880, 14,184 nonzeros | 8 / 8 | 0.32 + 3.57 | 259.89 | 4.87 |
| Laplacian `grid-64x80-k8` | 5,120, 25,312 nonzeros | 8 / 8 | 0.58 + 6.30 | 262.88 | 8.62 |
| Laplacian `grid-128x128-k16` | 16,384, 81,408 nonzeros | 16 / 16 | 1.86 + 40.21 | 298.07 | 47.66 |

**Dense Gaussian application workload.** Form the unit-diagonal dense matrix $K_{ij}=\exp(-\lVert x_i-x_j\rVert_2^2/2)$ with no rescaling or diagonal shift. Kressner, Ma and Shao use uniform features, this Gaussian formula, $n=1024,2048,4096,8192$, $k=5n/1024$ and block width $8n/1024$. Section 5.4 and Fig. 4 give the dense GPU experiments. The first three sizes and published block widths are adopted. Eight features per point, NumPy uniform samples on $[0,1)$ in place of LAPACK XLARNV, and omission of the 8,192 case in this stage are local decisions. The paper's §5.1, Eq. (8), uses `1e-12` and preconditioning in its study. This run keeps the pilot tolerance, timing procedure and unpreconditioned solver. The rotated dense pilot instead prescribed an eigenspectrum with a fixed target gap and applied $QDQ^T$. For the raw Gaussian kernel, the features determine the spectrum and the boundary gap. [Gaussian configuration](gaussian.json) · [Kressner et al., §5.4](https://arxiv.org/pdf/2302.12528#page=14) · [Fig. 4](https://arxiv.org/pdf/2302.12528#page=15) · [§5.1, Eq. (8)](https://arxiv.org/pdf/2302.12528#page=12)

**Sparse Laplacian workload.** Use the unscaled five-point Dirichlet Kronecker sum of two 1D tridiagonals with diagonal 2 and off-diagonal −1. Knyazev's §5, Example 5.1 and Fig. 5.1 use the five-point Dirichlet Laplacian with 361 unknowns and report 3 and 10 eigenpairs without preconditioning. Kressner et al. give a different 2D-Laplace matrix with 25,000 rows and 114,990 nonzeros in §5.3, Table 3. Their Fig. 2 includes GPU timings with 30 requested pairs and a block of 45. The local dimensions and counts in the table are adaptations. The first two cases grow the stencil at fixed block width. The largest is an optional square-grid stage with a wider block and potentially repeated eigenvalues. Changes between that case and the smaller grids cannot isolate dimension from block width or geometry. The validator records the reference gap at the requested boundary. [Laplacian configuration](laplacian.json) · [Knyazev (2001), §5, Example 5.1 and Fig. 5.1](https://citeseerx.ist.psu.edu/document?doi=aaafd3e16d75ed0c06fb2a2fd1a0a26a396ce263&repid=rep1&type=pdf) · [Kressner et al., §5.3, Table 3](https://arxiv.org/pdf/2302.12528#page=13) · [Fig. 2](https://arxiv.org/pdf/2302.12528#page=14)

The GPU estimate uses FP64 dense or int64 COO matrix storage, plus 20 tall blocks and 12 projected arrays sized at up to three block widths. It is a planning model. The 256 MiB allowance is inherited from the pilot. All six cases fit the **6,103 MiB snapshot** by this model. At execution the runner checks live free VRAM before preparing the fixture and again before each attempt. It also checks available physical RAM on Windows where reported. The host model includes temporary matrix copies and reference work. The Gaussian reference uses a dense CPU symmetric eigendecomposition outside timing and may take substantial time at 4,096. CUDA contexts, library workspaces, and desktop load can change actual usage. The logs record live free VRAM and PyTorch allocator peaks for each solve attempt.

The Gaussian reference gives its lowest eigenvalues and spectral norm. The grid uses analytic sums of the 1D Dirichlet spectra and keeps host residual evaluation sparse. The raw kernel's larger norm means the fixed native `5e-9` tolerance need not imply the inherited absolute-residual gate. The dry run reports a conservative bound derived from $\lVert K\rVert_2\le n$, and the executed run reports a second bound from the CPU reference norm. A native convergence flag and a failed independent check can coexist. We retain both results without rescaling the matrix, changing a tolerance or retrying at a different cap.

## Dry run and exact PowerShell commands

Run from the repository root with [the pinned Windows baseline environment](../gpu_baseline/README.md).

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m gpu_performance.run --config gaussian --dry-run --available-vram-mib 6103
& $Python -m gpu_performance.run --config laplacian --dry-run --available-vram-mib 6103
```

Dry-run mode builds no matrices and imports no PyTorch. Add `--case <id>` to estimate only one workload. Recheck `nvidia-smi` before running and advance after reviewing the smaller results. Either profile requires an explicit single case for execution. Each line below independently chooses a timestamped unique output directory under `artifacts/gpu-manual/`.

```powershell
& .\gpu_performance\Run-Workload.ps1 -Config gaussian -Case gaussian-1024-k5
& .\gpu_performance\Run-Workload.ps1 -Config gaussian -Case gaussian-2048-k10
& .\gpu_performance\Run-Workload.ps1 -Config gaussian -Case gaussian-4096-k20
& .\gpu_performance\Run-Workload.ps1 -Config laplacian -Case grid-48x60-k8
& .\gpu_performance\Run-Workload.ps1 -Config laplacian -Case grid-64x80-k8
& .\gpu_performance\Run-Workload.ps1 -Config laplacian -Case grid-128x128-k16
```

For direct invocation, pass a fresh output path, for example `& $Python -m gpu_performance.run --config gaussian --case gaussian-1024-k5 ('artifacts/gpu-manual/gaussian-1024-k5-' + [guid]::NewGuid().ToString('N'))`. The runner records synchronized wall times, memory peaks, warnings, iterations, native status, independent metrics, environment metadata, exact inputs, and hashes. Exit 1 indicates at least one measured attempt lacked a valid solution. Inspect `attempts.jsonl` for failed or skipped attempts and `summary.json` for time to a valid solution. Keep the logs and exported eigenpairs when reporting results.

## What happened in the two completed 32 × 40 grid cases

The archived five measurements per case all returned at step 300. The last requested pair was above both the independent absolute residual gate and the native stopping test. Earlier requested pairs satisfied the stopping test. No warning or exception was recorded for these attempts.

| Case | Native converged prefix | Last-pair absolute residual | Last-pair native quotient recomputed from saved arrays | Maximum eigenvalue error | Orthogonality error |
|---|---:|---:|---:|---:|---:|
| Grid 32 × 40, $k=4$ | 3 / 4 | `6.829e-7` | `1.498e-7` | `2.139e-12` | `1.596e-14` |
| Grid 32 × 40, $k=8$ | 7 / 8 | `1.357e-7` | `2.977e-8` | `1.116e-13` | `3.922e-14` |

PyTorch can return the current approximation either when its consecutive converged count reaches $k$ or when its iteration budget runs out. These runs exhausted the budget without native convergence and also failed independent residual validation. The archive establishes the exit mechanism. The archived final pairs do not show whether additional iterations would converge or whether the last residual had plateaued. A longer cap or preconditioning would be a separate experiment with its own rationale and results. [Archived attempts](../performance_runs/rtx3060ti_2026-11-22_scaling_pilot/attempts.jsonl) · [PyTorch stopping logic](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L783-L824)
