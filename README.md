# ai-gpu-eigensolver-research
Research on AI-agent-guided development and optimization of GPU numerical algorithms, focusing on LOBPCG and CheFSI, with performance benchmarking and numerical correctness validation.

## CPU LOBPCG pilot

From the repository root, run the CPU tests and write a fresh pilot CSV to a path of your choice.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.run_cpu_lobpcg --output results/cpu_lobpcg_pilot_local.csv
```

The pilot requests the three smallest eigenpairs of each 100 × 100 matrix. It runs separated, clustered, rotated, and Laplacian matrices with initialization seeds 42, 43, and 44. The matrix seed is fixed at 42. The solver uses tolerance `1e-7` and at most 300 iterations.

Each CSV row includes the residual norms in ascending computed eigenvalue order, the maximum absolute residual and eigenvalue errors, the Frobenius orthogonality error, warnings, convergence and validation status, and solver-only wall time. The provisional validation limits are `1e-7` for the absolute residual, `1e-5` for the absolute eigenvalue error, and `1e-8` for the orthogonality error. The command writes all 12 rows and exits with status 1 if any run fails validation.

The CSV records the Python, NumPy, and SciPy versions, platform, processor, and configured BLAS/OpenMP thread environment variables. A JSON `null` thread setting means the variable was unset. For comparable runtime measurements, record the BLAS backend and effective thread counts and use warm-ups and repeated timings. The pilot takes one timing per input.
