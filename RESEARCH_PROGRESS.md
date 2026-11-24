# Research progress

Checkpoint date: 2026-11-24 (Asia/Colombo). Active branch: experiments/gpu-scaling.

## Objective

Measure whether correctness-aware feedback improves AI-guided GPU LOBPCG implementation optimization while preserving independently validated eigenpairs. Keep parameter selection and implementation gains separate. The current stage establishes the controls and characterizes implementation bottlenecks.

## Completed work and findings

- The 12-case CPU pilot retained its clustered seed-43 failure. Diagnostics distinguish absolute residual from scale-normalized backward error. No historical threshold was relaxed.
- The original GPU scaling pilot produced 15/25 valid measured solves. The next six large workloads exhausted 300 steps and failed independent validation. The grid convergence experiment at 48×60 established a valid 462-step run with the cap raised to 900. The ordinary unmodified performance baseline reproduced 12/12 valid measurements.
- Original parameter search produced 73/106 valid measurements. Expanded grid search retained the width-1.6 winner and its two successful larger holdouts. The smallest-eigenvalue synthetic Gaussian cases did not provide a valid baseline.
- The original Fashion 2048 largest-eigenpair control stopped natively at step 14 but failed the absolute residual gate. Both scale-aware recovery settings passed. The Fashion test archive MD5 correction preserved both preparation failures and the missing-file skip in the historical runs.
- The two dense development campaigns produced 208 valid GPU solves. The linked Fashion 8192 continuations added 30 valid solves, including all 24 held-out measurements. Widths 10 and 13 trade places by seed at 4096. The pooled winner changed across campaigns, with only 49 µs separating the second campaign medians. Width 13 is the proposed common Fashion implementation baseline on complete development coverage. Both historical winners remain frozen.
- Latest profiling outputs cover 48×60 and 128×128 grids plus Fashion 2048 and 4096. [Capture audit and bottlenecks](gpu_application/PROFILE_SUMMARY.md). [Dense report and per-seed evidence](gpu_application/DENSE_ANALYSIS.md).

## Baselines and independent gates

Use upstream PyTorch 2.11.0+cu126 FP64 ortho with no preconditioner or shift. The 48×60 standard grid benchmark requests the eight smallest eigenpairs at block eight, tolerance 5e-9 and cap 900. A tuned 128×128 comparison requests 17, uses width 28 and the same cap. Fashion profiles use k=8 at the largest end and width 13, cap 900, with native tolerance 0.5 min(5e-9, 1e-7/[2‖A‖₂ sqrt(1+1e-8)]). The independent gates are max absolute residual 1e-7, max absolute eigenvalue error 1e-5 and Frobenius orthogonality 1e-8. Backward and subspace errors are recorded diagnostics.

## Dataset locations

- Tracked CPU results in results/. Local GPU archives under artifacts/ and performance_runs/. Exact storage totals are in the [storage inventory](gpu_application/PROFILE_SUMMARY.md).
- Original and expanded autotuning in artifacts/gpu-autotune and artifacts/gpu-autotune-expanded. Application inputs, qualifications and recovery in artifacts/application-inputs and artifacts/gpu-application.
- Dense development and linked holdouts in artifacts/gpu-application-dense and artifacts/gpu-application-dense-continuations. Combined JSONL, figures and manifest in artifacts/dense-campaign-analysis-v2.
- Latest profile directories use tag 20261124-185352-7088422fb5ff431b8b33c17d84481e73 under artifacts/gpu-valid-baseline/profile and artifacts/gpu-implementation-profile. Compact [capture and dataset provenance](gpu_application/profile-checkpoint.json) records paths, hashes and audit counts.
- Same-drive backup copies in artifacts/research-backups. Copy to a separate local drive for disk-failure recovery. No raw fixtures, eigenpairs, or traces belong in Git.

## Literature and open issues

- Knyazev (2001), §§7 and 10, residual and invariant-subspace accuracy. [Paper](https://doi.org/10.1137/S1064827500366124)
- Duersch et al. (2018), §4.3 Eq. (9), scale-aware backward error. [Paper](https://arxiv.org/pdf/1704.07458)
- Nottoli et al. (2023), §§2, 3.1.3 and 3.2, spectral separation, locking and orthogonalization. [Paper](https://link.springer.com/article/10.1007/s00214-023-03010-y)
- Kressner, Ma and Shao, §5.4 and Fig. 4, Gaussian padding and mixed-precision comparisons. [Paper](https://arxiv.org/pdf/2302.12528)
- Schölkopf, Smola and Müller (1998), §4 and centering appendix, kernel PCA. [Paper](https://alex.smola.org/papers/1998/SchSmoMul98.pdf)
- Engineering cases still need authentic SuiteSparse files, sparse CPU references, and valid GPU qualifications. Stiffness-only eigenpairs do not establish physical vibration modes. Fashion 16384 remains a host-memory and CPU-reference stress case. Mixed precision needs its own accuracy protocol. No implementation edits have been evaluated.

## Git history

| Commit | Scope |
|---|---|
| 22daaf5 | Archived GPU LOBPCG v1 tag |
| 8d1074f | GPU convergence diagnostics |
| f89b819 | Valid-solution GPU benchmark and profiling infrastructure |
| 6ba1a95 | Original and expanded correctness-aware parameter searches |
| b82db32 | Sparse and dense application suite |
| Checkpoint containing this file | Dense recovery and campaigns, checksum correction, linked holdouts, analysis and profile audit |

Use git log -6 --oneline to obtain the checkpoint hash and exact subjects.

## Tomorrow

1. Confirm the branch and inspect the recorded device tables and synchronization counts. Review the distinction between profiled operation time and ordinary time to valid solution.
2. Freeze the upstream revisions, fixtures, seeds, candidate widths and unchanged validator. Generate fresh disjoint Fashion samples and fresh grid shapes/seeds for sealed final evaluation before either feedback arm sees results.
3. Fix equal proposal, timing and GPU budgets with matched arm ordering. Start both arms from the same baseline and vary only the feedback fields. Log invalid attempts for both arms. See the [controlled comparison design](gpu_application/DENSE_ANALYSIS.md).
4. Review which single implementation hypothesis the traces justify and agree on the permitted edit scope before running any agent optimization. Keep parameter changes and mixed precision out of the first implementation comparison.

```powershell
git status -sb
git log -6 --oneline
Get-Content gpu_application/PROFILE_SUMMARY.md
Get-Content gpu_application/DENSE_ANALYSIS.md
& .\.venv\Scripts\python.exe -m gpu_application.audit_checkpoint artifacts/checkpoint-recheck.json
```

The audit command is CPU-only. Use a fresh output filename for a new audit.
