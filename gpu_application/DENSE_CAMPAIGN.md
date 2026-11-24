# Dense application autotuning campaign

## Preserved qualification evidence

The original Fashion-MNIST 2048 control at native tolerance 5e-9 remains INVALID at 14 iterations, with max absolute residual 3.821317712e-7. CPU verification checked nine files and one original export. The separate seed-43 recovery archive verified 11 files and two exports. Both recovered settings had eight native converged pairs and no warnings.

| Metric | recovery-tight | recovery-tight-padded |
|---|---:|---:|
| Block width | 8 | 13 |
| Native tolerance | 1.436359309361816e-10 | 1.436359309361816e-10 |
| Iterations | 17 | 11 |
| Solver wall seconds | 0.315377700 | 0.088816500 |
| Time to valid solution seconds | 0.342016900 | 0.096509700 |
| Maximum absolute residual | 5.388222866e-9 | 1.197902671e-8 |
| Maximum absolute eigenvalue error | 1.350031198e-13 | 1.989519660e-13 |
| Frobenius orthogonality error | 8.204611378e-15 | 1.042894915e-14 |
| Maximum backward error | 1.547884823e-11 | 3.441237324e-11 |
| Sine of largest principal angle | 2.403896493e-10 | 1.253262493e-10 |
| Peak allocated bytes | 44,442,624 | 44,944,896 |
| Peak reserved bytes | 56,623,104 | 58,720,256 |

These are sequential diagnostic runs with potentially different warm state. They motivate repeated comparison rather than a speedup estimate. The launcher verifies both archives and checks that both recovery rows passed before starting. The 2048 campaign fixture is copied from the recovery archive with the exact original fixture digest.

## Settings and sequence

All candidates use upstream FP64 ortho, no shift or preconditioner, k=8 and cap 900. The centered kernel seeks the largest modes and the rotated control the smallest. Keep k fixed to compare size scaling. The independent gates remain max absolute residual 1e-7, max absolute eigenvalue error 1e-5 and Frobenius orthogonality error 1e-8. Backward and subspace errors are diagnostics. See [recovery derivation](FASHION2048_RECOVERY.md) and [application design and sources](README.md).

For each fixture, compute the operator norm from an independent CPU reference: LAPACK EVR at the largest eigenvalue of the centered kernel, or the known extremal eigenvalue 8 of the controlled rotated spectrum. The archived 2048 norm comes from its CPU reference. Compute native tolerance as 0.5 min(5e-9, 1e-7/[2‖A‖₂ sqrt(1+1e-8)]). The factor 0.5 supplies margin and reproduces the successful recovery. The bound follows from the maximum native denominator for a Ritz pair that meets the orthogonality gate. It is an exact-arithmetic sufficient bound conditional on native stopping. It does not guarantee convergence.

| Candidate | Width | Rationale |
|---|---:|---|
| dense-reference | 8 | Reproduces recovery-tight. Separately qualified as the performance reference on each fixture. |
| dense-reference-padded | 13 | Reproduces recovery-tight-padded and retains the literature-inspired ratio 1.6. |
| dense-width125 | 10 | Exploratory moderate padding tests less projected work than width 13. |
| dense-width200 | 16 | Exploratory doubling tests whether the extra directions pay for the larger projected problem. |

The width ratio adapts the padding in [Kressner, Ma and Shao, §5.4 and Fig. 4](https://arxiv.org/pdf/2302.12528) to the kernel PCA largest-end problem. Neither that paper nor the two recovery timings establish an optimal width. Keep cap 900 fixed to isolate width and avoid using iteration-budget changes to explain timing differences.

1. Run Fashion-MNIST 2048, then 4096, followed by rotated 2048 and 4096 as separate synthetic comparators. Doubling n quadruples matrix bytes and dense operator work per column while retaining eight requested modes. The Fashion 4096 sample extends the same train permutation. Each workload requires a valid scale-aware reference qualification at seed 43 before screening. The legacy control remains available in the ordinary application mode and its failure remains in its original archive.
2. Screen four widths at seed 47. Retain both recovered width settings as anchors and promote at most one additional valid width. Confirm with seeds 54 and 55, three measurements per seed per candidate after one warmup per candidate. Use identical prefixes across widths and alternate timing order. The launcher requires both anchors to pass all six measurements on 2048 before advancing. Each workload needs a reference and winner with six valid measurements. Among fully valid candidates, the winner minimizes median time to a valid solution. A failed or skipped reference blocks progression.
3. Freeze the Fashion 4096 selection and its digest before opening the Fashion 8192 test-split fixture. Evaluate the frozen width and the scale-aware reference, deduplicating when identical. Qualify the reference on 8192 with seed 43, then evaluate with fresh seeds 61 and 62 and the same repeat scheme. Held-out failures remain observations and do not cause reselection. Rotated scores do not influence the kernel holdout. This holdout assesses parameter transfer and should not be reused as a hidden final test if results are shown to future agents.

## Cost and feasibility

| Workload size | Modeled GPU preflight | Modeled host preflight | Raw FP64 matrix |
|---|---:|---:|---:|
| 2048 | 550 MiB | 768 MiB | 32 MiB |
| 4096 | 651 MiB | 1,536 MiB | 128 MiB |
| 8192 | 1,045 MiB | 4,608 MiB | 512 MiB |
| 16384 | 2,601 MiB | 16,896 MiB | 2,048 MiB |

Device estimates include the maximum width and 512 MiB reserve. The live preview observed 6,427 MiB free GPU and about 17.28 GiB available host memory. The 16384 model fits that snapshot, with only about 0.78 GiB of host headroom. That is insufficient evidence to launch it as part of this campaign. Kernel construction and dense CPU EVR can dominate and the model is not an allocator bound. Recheck live memory after 8192 and treat 16384 as an explicit separate stress case. No launcher step runs it.

Up to 23 measured or qualification attempts and three warmups per development workload, plus up to 13 measurements or qualifications and two warmups on holdout, gives **105 measured or qualification attempts and 14 warmups**. CPU preparation adds five setup records. Fewer widths may advance. Retries add records without overwriting interrupted attempts. At hypothetical averages of 1, 5 or 20 seconds per GPU attempt, the GPU stage totals about 2, 10 or 40 minutes, plus CPU references, exports, verification and telemetry. Dense reference cost grows cubically and should be measured separately. Plan for 2 GiB of campaign storage plus a separate backup. The five primary matrices alone total about 832 MiB before eigenpairs, references and ledgers. Add at least 3 GiB if running the optional stress case separately.

## PowerShell from repository root

Save the original Fashion-MNIST train and test image gzip files in artifacts/application-inputs. The fixture builder checks the official digests.

```powershell
.\gpu_application\Launch-Dense.ps1 -Plan
$Run = 'artifacts/gpu-application-dense/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N')
.\gpu_application\Launch-Dense.ps1 -Output $Run
# After an interruption and clearing any STOP sentinel in the affected case directory:
.\gpu_application\Launch-Dense.ps1 -Output $Run -Resume
```

The launcher verifies every completed case, keeps a SHA-256 index of its manifests, and stops on a missing prerequisite. Each case has an authoritative attempt ledger, CSV/JSONL, fixture and reference, eigenpair exports, environment, telemetry, checkpoint and manifest. Monitor with nvidia-smi -l 2 or inspect the latest per-case attempt JSON. Ctrl+C or a STOP file in the active case directory requests interruption. Resume uses the same sources, commit and environment. Completed failures and skips stay in their slots. To change the experimental settings, use a separate run with explicit provenance. Back up the complete campaign and its referenced input archives locally.

To independently revalidate one case after backup:

```powershell
& .\.venv\Scripts\python.exe -m gpu_application.run --dense --mode verify --case fashion2048 (Join-Path $Run 'fashion2048')
```
