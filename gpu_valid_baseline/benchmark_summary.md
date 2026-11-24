# Unmodified GPU LOBPCG baseline: benchmark record

This review summary records the manually executed RTX 3060 Ti run. The raw output directories remain local and unmodified. Provenance hashes and byte sizes for every benchmark/profile output, the input matrix archive, and the successful diagnostic result are in [benchmark_provenance.json](benchmark_provenance.json).

## Solver configuration and validation

- Matrix: Dirichlet 48 × 60 grid Laplacian, 2,880 unknowns; input archive SHA-256 `eee5cd1a73aae7aa43bd65c1967ab3daa09fa8f9ab33c597e89c61b33bff8e0a`. This is the archived grid benchmark input, not a newly generated matrix.
- Solver: `torch.lobpcg`, `method=ortho`, smallest eigenpairs, block size 8, 8 requested eigenpairs, float64, no preconditioner, native tolerance `5e-9`, maximum 900 iterations. This is the unmodified baseline configuration; all twelve measured solves stopped at 462 iterations (native termination `CONVERGED`). The cap is justified by the observed stop for this specific input/settings, not a general convergence guarantee.
- Independent validation retained existing provisional gates: max absolute residual ≤ `1e-7`; max absolute eigenvalue error ≤ `1e-5`; Frobenius orthogonality error ≤ `1e-8`. No threshold was changed. Backward errors and reference gap were also reported diagnostically, without a pass/fail limit.
- All 3 warmups and all 12 measured attempts were valid. No measured-run solver warnings were recorded. Max absolute residual was `2.231354e-08`, max absolute eigenvalue error `4.322931e-15`, orthogonality Frobenius error `2.196675e-14`, and max normalized backward error `2.777813e-09`. The reference gap at the requested boundary was `1.084090e-03`.
- Maximum per-run PyTorch allocated memory: `12,064,768` bytes; reserved memory: `25,165,824` bytes. These are framework-reported peaks for the measured solve, not total board usage.

## Timing results

There were 3 warmups followed by 12 measurements. CUDA synchronization is applied by the runner around timed solver work; timings are wall-clock seconds as recorded by the runner. Report median, range, and median absolute deviation (MAD), retaining all samples in `attempts.jsonl`.

| Quantity | Median (s) | Min (s) | Max (s) | MAD (s) |
|---|---:|---:|---:|---:|
| Solver wall time | 1.553420 | 1.416988 | 1.981378 | 0.109850 |
| Time to independently valid solution | 1.554998 | 1.418690 | 1.982853 | 0.109893 |
| Valid-solution time plus shared setup | 1.559387 | 1.423079 | 1.987242 | 0.109893 |

The separately accounted shared setup was archive checksum load/CSR reconstruction (0.003855 s) and CPU reference recomputation/check (0.000534 s). Individual per-attempt host-input, upload/layout, solver, download, and validation timings remain in raw `attempts.jsonl`.

## Profiling record (separate diagnostic run)

One profiler capture was valid; it is not a performance timing sample. Profiler summary counted 57,046 GPU kernel events. Top reported device operations include `aten::mm` (see operators_device.txt); see the raw operator tables for complete rankings. The captured CPU table reports `aten::mm` at 286.261 ms self CUDA, `aten::_linalg_eigh` at 121.337 ms self CUDA, and `cudaStreamSynchronize` at 6,976 calls / 156.043 ms host API time. Kernel launch overhead was substantial (53,423 `cudaLaunchKernel` calls, 491.036 ms self CPU in the captured table). Allocator profiler recorded 77,362 GPU memory events; peak allocator values from the ordinary run are given above. Profiling adds overhead and must not be compared directly to uninstrumented timing.

The local console emitted PyTorch's profiler warning that events are cleared at cycle end unless `acc_events=True`; this run had one capture cycle. It does not alter the ordinary benchmark results. Raw trace is approximately 159 MiB and remains local.

## Recorded environment and provenance

- GPU: NVIDIA GeForce RTX 3060 Ti (compute capability 8.6), 8 GiB; driver 610.88.
- OS / Python: Windows-10-10.0.26300-SP0; 3.10.6.
- PyTorch: 2.11.0+cu126 (CUDA build 12.6); NumPy 2.2.6; SciPy 1.15.3.
- CUDA Toolkit: 13.5.
- Run source commit: `8d1074fe27f0b2199138a30d0d00406e468be1aa`. Source hashes captured in each `run.json`; complete hashes of all generated output files and the referenced input/diagnostic are in the manifest.
- Benchmark outputs: `artifacts/gpu-valid-baseline/benchmark/20261123-222103-f0fb293377484bc5ae85f3fd0d2d4b3f/`; profiler outputs: `artifacts/gpu-valid-baseline/profile/20261123-222139-336bd01bdd3f43eea8eceabad27ac373/`. They remain untracked local artifacts, including all NPZ files and the large `trace.json`; no generated binaries or traces are added to the commit.

## Scope

This is a reproducibility record for the unmodified baseline. It reports measured results and profiler observations without claiming an optimization or speedup. Thresholds remain the inherited provisional validation gates and should be reviewed scientifically before they are treated as universal acceptance requirements.
