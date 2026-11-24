# GPU profiling checkpoint

Four captures from the 2026-11-24 profiling session are complete. Each has two valid warmup rows, one valid capture, an eigenpair export, CPU and device operator tables, and a Chrome trace. CPU revalidation passed for all four capture exports. Parsing the traces independently reproduced the saved CUDA kernel, synchronization and memory event summaries.

| Capture | Iterations | Max absolute residual | CUDA kernels | Peak allocated / reserved (MiB) | Matrix multiply self CUDA | Projected eigensolve self CUDA |
|---|---:|---:|---:|---:|---:|---:|
| Grid 48×60, k=8 | 462 | 2.2314e−8 | 57,046 | 11.51 / 24 | 294.55 ms | 127.63 ms |
| Grid 128×128, k=17 | 245 | 2.2238e−8 | 75,585 | 71.37 / 108 | 868.50 ms | 813.32 ms |
| Fashion 2048, width 13 | 12 | 4.0422e−9 | 1,980 | 42.86 / 56 | 57.94 ms | 12.21 ms |
| Fashion 4096, width 13 | 11 | 1.9157e−8 | 1,915 | 140.21 / 152 | 157.95 ms | 11.95 ms |

The device-column entries are the profiler's self CUDA attributions for aten::mm and aten::_linalg_eigh. Aggregated operator and kernel durations can overlap and do not substitute for time to a valid solution.

- **Sparse grids.** Dense block products and projected eigensolves were the top operators even though the original operators were sparse. The 128×128 capture also showed cuSPARSE load-balancing SpMM kernels, about 126 ms across 491 events of the leading implementation. The 48×60 and 128×128 captures recorded 6,976 and 3,564 stream synchronization calls, with 174 ms and 1,047 ms of summed host API duration. Investigate which reductions, scalar reads and projected solves force these waits, and measure repeated sparse conversion or allocation work before changing formats. Host API duration includes waiting for outstanding kernels.
- **Dense kernels.** Matrix multiplication accounted for about 75% and 84% of operator self CUDA at 2048 and 4096. The 4096 trace also showed about 15.4 ms in pageable host-to-device copies. Prioritize redundant block products and workspace reuse, and treat persistent device residency as a separate end-to-end experiment. The captures do not justify a change to numerical precision.
- **Warnings.** The small grid logged the PyTorch sparse-invariant setting warning in its first warmup and none in its captured row. Both dense captures logged the single-cycle profiler event-clearing warning. CUDA events and capture exports were independently verified. The tuned grid capture did not persist a warnings field, so absence of warnings cannot be verified from its archive.

## Archive and backup checks

The audit verified 1,529 entries in 19 original manifests, 1,538 entries in 20 backup manifests, 48 entries in supplementary provenance manifests or dataset indexes, and 1,586 additional original-to-backup file comparisons. Some early artifacts have no individual manifest; the audit does not certify files outside its listed manifest coverage. A new same-drive copy of all four latest captures is under artifacts/research-backups/profiling-checkpoint. [Exact paths, file hashes, metrics and warning fields](profile-checkpoint.json).

## Storage inventory

The listed original datasets occupy **3,982,520,270 bytes (3.71 GiB)**. Same-drive backup copies occupy **3,674,114,082 bytes (3.42 GiB)**. Total storage is **7,656,634,352 bytes (7.13 GiB)**, including both analysis exports and backup copies. The inventory measures logical file sizes.

| Local directory | MiB |
|---|---:|
|---|---:|
| `artifacts/application-inputs` | 29.42 |
| `artifacts/dense-campaign-analysis-v1` | 1.08 |
| `artifacts/dense-campaign-analysis-v2` | 1.30 |
| `artifacts/gpu-application` | 64.73 |
| `artifacts/gpu-application-dense` | 682.43 |
| `artifacts/gpu-application-dense-continuations` | 1,040.45 |
| `artifacts/gpu-autotune` | 222.95 |
| `artifacts/gpu-autotune-expanded` | 1,108.13 |
| `artifacts/gpu-convergence` | 3.16 |
| `artifacts/gpu-implementation-profile` | 138.91 |
| `artifacts/gpu-manual` | 177.29 |
| `artifacts/gpu-scaling-20261122-183608` | 3.41 |
| `artifacts/gpu-valid-baseline` | 320.61 |
| `artifacts/research-backups` | 3,503.91 |
| `performance_runs` | 3.41 |
| `results` | 0.75 |

The latest small grid capture was saved under artifacts/gpu-valid-baseline/profile, while the other three use artifacts/gpu-implementation-profile. The [profiling runbook](DENSE_ANALYSIS.md#profiling-and-controlled-agent-design) now follows that layout.
