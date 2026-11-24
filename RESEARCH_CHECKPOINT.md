# Handoff for a new conversation

Research goal: compare runtime-only versus correctness-aware AI feedback for upstream PyTorch CUDA LOBPCG implementation optimization. Work on experiments/gpu-scaling. Preserve main, the gpu-lobpcg-baseline-v1 tag at 22daaf5, failed runs, and the existing validation gates. Use RESEARCH_PROGRESS.md from the latest branch checkpoint as the source index.

Hardware: RTX 3060 Ti, Windows, pinned PyTorch 2.11.0+cu126. FP64 independent gates are max absolute residual 1e-7, max eigenvalue error 1e-5 and orthogonality Frobenius error 1e-8. Backward and subspace errors are reported. The validated Fashion baseline uses width 13 for eight largest eigenpairs, scale-aware tolerance, and cap 900. The sparse control is the archived 48×60 grid with eight smallest eigenpairs and cap 900. A tuned 128×128 grid is also profiled.

Evidence: two dense development campaigns have 208 valid solves. Two Fashion 8192 continuations have 30 valid solves, including 24 held-out measurements. The original Fashion qualification and checksums failures are preserved. Dense 4096 widths 10 and 13 switch lead across seeds. Their tiny pooled timing differences do not establish a universal winner. The original smallest-end Gaussian experiments are a separate failure history.

Four profiler captures were saved and audited. Start with gpu_application/PROFILE_SUMMARY.md, then gpu_application/DENSE_ANALYSIS.md. Raw data and backups are local under artifacts/. The checked-in provenance points to them. No solver optimization has begun.

Next: agree on one trace-supported implementation hypothesis, seal fresh final inputs, and freeze matched agent budgets plus the independent validator before comparing feedback arms. Do not rerun today's workloads automatically. Ask before committing or pushing and keep raw outputs local.
