# Validated grid timing baseline and CUDA profiling

## Fixed workload

Use the unmodified Windows PyTorch `2.11.0+cu126` wheel on the RTX 3060 Ti. Replay the archived 48 × 60 unscaled five-point Dirichlet grid in FP64 with $B=I$, eight smallest eigenpairs, the original eight starting columns, `method="ortho"`, no preconditioner, native tolerance `5e-9` and cap 900. The runner checks the SHA-256 of both the successful diagnostic record and the exact input NPZ before use. It rejects different scientific settings and does not regenerate the matrix or initialization. Stage those two local archives and the original workload `summary.json` if moving to another checkout. [Benchmark configuration](config.json) · [Source experiment](../gpu_convergence/README.md)

The 900-step cap carries forward the successful `grid-cap900` diagnostic, which converged at step 462 with maximum absolute residual `2.231e-8`. This is evidence for this specific matrix, start, solver and environment. It gives no general guarantee and step 462 is recorded as a comparison point. The timed run records the observed stopping iteration for every attempt. For a valid result, require native convergence and all three inherited independent gates: maximum absolute residual `1e-7`, maximum absolute eigenvalue error `1e-5`, and Frobenius orthogonality error `1e-8`. Report per-pair Duersch backward error without a new acceptance threshold. [Acceptance settings](../gpu_baseline/benchmark.json) · [Duersch et al., §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458#page=11)

## Timing protocol

Run three full warm-ups and then twelve measured solves in one fresh process. Keep the warm-up results and exclude them from statistics. The fixed warm-up count gives CUDA context and library initialization and the allocation cache time to settle without choosing a cutoff from the results. Each attempt starts from the same CPU-resident archive and places fresh operator and initial tensors on the GPU. Twelve repetitions give a descriptive median, range and median absolute deviation at modest cost. Repeated solves on one fixed input describe timing variability on this host. To assess between-process drift later, repeat the entire command under comparable conditions in another fresh process. Keep those sessions separate.

| Measured phase | Scope |
|---|---|
| One-time archive setup | Read and verify the stored fixture, reconstruct host CSR, and load the archived initial block and spectrum. No matrix or start generation is performed. |
| One-time reference work | Independently solve the two small CPU tridiagonal axes, form all eigenvalue sums, and check against the archived reference. Kept separate from the repeated validation timer. |
| Per-attempt host input preparation | Convert CSR to COO and prepare the integer index array. |
| Upload and device layout | Place matrix and starting block on the GPU, coalesce COO, then synchronize. |
| Solver-only wall time | Start after upload synchronization, call upstream LOBPCG with a tracker that reads two Python integers, and stop after GPU synchronization. Includes CPU dispatch and native synchronization inside PyTorch. |
| Download and validation | Bring returned eigenpairs to host, synchronize, then independently validate against the already verified CPU reference and archived operator. |
| Time to valid solution | Host input preparation through completed independent validation. Populate this field only when native convergence and the independent gates both pass. One-time setup appears separately in `run.json`. The log also reports the sum of valid attempt time and shared setup as a separate figure. This sum is not a cold-process measurement. |

Flush each attempt record and archive the returned measurement eigenpairs after timing. Include unsuccessful attempt timings and completed stages in the raw results. Compute solver-only and time-to-valid-solution summaries only from valid measured calls and publish counts for all outcomes. Record allocator peaks and initial free VRAM. The preflight allowance for this fixture is about 260 MiB, and the allocator figures have a narrower scope than process-wide GPU memory. Use the same driver, wheel, display load and power policy across comparisons and preserve the recorded metadata. Synchronization makes wall timing cover queued device work, and the brackets themselves add overhead. [PyTorch CUDA synchronization](https://docs.pytorch.org/docs/2.11/generated/torch.cuda.synchronize.html)

## Separate diagnostic profiling

The profiling command starts a separate process with two ordinary warm-ups and one CPU + CUDA PyTorch Kineto capture. Annotated stages distinguish host layout, upload/coalescing, solver, download and independent CPU validation. Enable shape and memory events, retain the Chrome trace, and rank PyTorch operators and GPU kernels separately. Inspect the timeline for CPU dispatch and idle gaps, `aten::_local_scalar_dense`, CUDA synchronization APIs, kernel durations and allocator events. Inspect COO SpMM, dense block products, small Rayleigh–Ritz eigensolves and orthogonalization first. These are source-based candidates. A measured ranking requires the local trace. Self CPU time includes host work or waits attributed to the operator; sums of kernel durations or runtime-call durations can overlap and do not equal elapsed solve time. PyTorch documents a synchronization in CUDA `torch.linalg.eigh`. [PyTorch profiling](https://docs.pytorch.org/docs/2.11/profiler.html) · [`torch.linalg.eigh`](https://docs.pytorch.org/docs/2.11/generated/torch.linalg.eigh.html) · [Pinned LOBPCG source](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L756-L943)

Capture adds overhead and the capture row contains no benchmark timing fields. If Windows Kineto/CUPTI support is absent or kernel events are missing, the profiler summary reports that condition. An explicit `--cpu-only-profile` captures host events for the same CUDA solve. For device and runtime timelines on systems with NVIDIA Nsight Systems, collect a separate CUDA API/kernel trace. Avoid combining profilers in one capture. [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

Future solver-level experiments can investigate Python dispatch, scalar synchronization, repeated allocation, basis reuse and use of existing PyTorch operations. Optimizing a sparse stencil block product or a fused vector update and reduction beyond the existing library calls would require a separate custom kernel or extension, its own validation, and evidence that the primitive dominates the trace. The baseline makes no such change.

## PowerShell commands

From the repository root with the pinned [Windows environment](../gpu_baseline/README.md):

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m gpu_valid_baseline.run --mode benchmark --plan
& $Python -m gpu_valid_baseline.run --mode profile --plan

$Bench = 'artifacts/gpu-valid-baseline/benchmark/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
& $Python -m gpu_valid_baseline.run --mode benchmark $Bench

$Profile = 'artifacts/gpu-valid-baseline/profile/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
& $Python -m gpu_valid_baseline.run --mode profile $Profile
```

A new directory is required for each invocation. For the host-only profiler fallback, use a fresh profile path and add `--cpu-only-profile`. Exit 1 means at least one measured or captured solve lacked a valid solution. Exit 2 indicates setup failure or missing trace coverage.

## Expected files

- Both modes write `run.json` with provenance, settings, environment and shared setup times; `attempts.jsonl` with the raw results; and `summary.json` with benchmark statistics or capture status.
- Benchmark mode writes `measurement-01.npz` through `measurement-12.npz` for attempts that return eigenpairs, with hashes in the log.
- Profiling writes `capture-01.npz` when eigenpairs return, `trace.json`, `operators_cpu.txt`, `operators_device.txt` when device kernel events are present, and `profile_summary.json`. Trace export failures are recorded in the profiler summary. Generated traces and arrays remain outside code review.

CPU tests check the reference spectrum, solve arguments and stage wiring, successful versus failed summary rules, and trace aggregation. A CPU Kineto smoke test verifies trace export. CUDA timings, exact reproduction of convergence at step 462, and GPU trace coverage remain to be measured locally.
