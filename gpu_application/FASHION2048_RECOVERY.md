# Fashion-MNIST 2048 qualification investigation

The historical archive is artifacts/gpu-application/fashion2048-f7db3112ea03462f9d126743fffc4f92. CPU verification matched nine file hashes and independently revalidated one eigenpair export. The FP64 upstream ortho control used seed 43, block 8, largest eight eigenpairs, no shift or preconditioner, tolerance 5e-9 and cap 900.

Native termination was CONVERGED with 8/8 at 14 steps. No warnings were recorded. Solver time was 0.304683 s and the complete attempt interval recorded by the runner was 0.334095 s. Time to valid solution was null. Peak PyTorch allocator usage was 42.38 MiB allocated and 54 MiB reserved. Free memory before the attempt was about 7,140 MiB by the CUDA runtime. Board telemetry separately reported 6,346 MiB free before and 6,224 MiB after; the readings have different scope and timing.

| Check | Observed | Limit |
|---|---:|---:|
| Maximum absolute residual | 3.821317712e-7 | 1e-7 |
| Maximum absolute eigenvalue error | 1.101341240e-13 | 1e-5 |
| Frobenius orthogonality error | 9.570314932e-15 | 1e-8 |
| Maximum normalized backward error | 1.097757059e-9 | Diagnostic |
| Largest principal angle sine | 8.955865445e-9 | Diagnostic |

Only the absolute residual gate failed. The first pair exceeded it by 2.821317712e-7 (3.8213× the limit), and the seventh exceeded it by 2.299941027e-9 (1.0230×). High eigenvalue accuracy and orthogonality do not imply small individual residuals.

## Independent spectral check

CPU LAPACK on the archived matrix gave spectral norm 174.051156365 and the next eigenvalue after the requested top eight was 11.2904849603, a gap of 5.10908441324. The eight reference values in descending order are 174.051156365, 114.580937438, 47.838525045, 35.100222487, 27.769702885, 24.412549149, 19.257928866, 16.399569374. The largest reference residual among the nine saved reference modes was 1.39e-13.

The exact centered kernel has a constant-vector nullspace and hence infinite ordinary condition number. The smallest stored-matrix eigenvalue was about 8.17e-14, at rounding scale, and the next was 8.89164e-4. The CPU spectrum indicates numerical rank 2047 under the convention n ε ‖A‖₂ and a non-null condition estimate of about 1.96e5. The positive target modes are separated from the null direction and the cutoff gap is substantial for this fixture. These observations and the 14-step native stop give no evidence of a PSD-induced breakdown here.

## Native tolerance

The pinned upstream stopping quotient is rᵢ/[(â+|λᵢ|)‖xᵢ‖₂] with B=I and â=‖AX₀‖F/‖X₀‖F. CPU reconstruction from the archived seed gave â≈4.159648735. The first and seventh pairs that failed the absolute check had reconstructed native quotients 2.14427e-9 and 4.36851e-9, both below 5e-9. This explains the observed mismatch. The CPU values reconstruct the test from the final export and are not native per-iteration records. [Pinned PyTorch 2.11.0, updates and convergence test](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_lobpcg.py#L756-L824)

In exact arithmetic â≤‖A‖₂ and the magnitude of a Ritz value is at most ‖A‖₂. Passing the orthogonality criterion implies each column norm is at most sqrt(1+1e-8). Consequently a sufficient native tolerance for the absolute residual gate is 1e-7/[2‖A‖₂ sqrt(1+1e-8)] ≈2.872718619e-10. Using the reconstructed â for this exact starting block can tighten the denominator bound and permits up to 5.611332009e-10, but this latter calculation is seed- and block-specific. Use half the uniform bound, approximately 1.436359309e-10, to leave margin for arithmetic and estimated norm error. This is a sufficient exact-arithmetic stopping conversion, not a guarantee of convergence or a replacement for independent gates. Normwise backward error uses the true operator norm rather than â. [Duersch et al., §4.3, Eq. (9)](https://arxiv.org/pdf/1704.07458)

## Controlled recovery

Use the exact archived matrix, reference and seed. First change tolerance alone with block 8. The second case changes only the search width relative to that first case, increasing it to 13 with the same starting-column prefix. Both retain upstream ortho and the 900-step cap. Padding can improve convergence on clustered problems, but it changes cost and by itself provides no residual guarantee. A larger cap at the original tolerance cannot address this early stop. If a strict run exhausts 900 with improving residuals, consider a separately labeled 1800-cap diagnostic after inspecting convergence. If a projected factorization actually fails, investigate its basis first. A separately approved positive identity shift can move a verified negative roundoff floor above zero, with eigenvalues corrected and validated against the original unshifted matrix. It changes the native stopping denominator. No shift is justified by these saved results.

Do not use two seed-43 diagnostics as timing or generalization evidence. If recovery succeeds, qualify other seeds with the same independent gates before promotion to timing, then rebuild the norm-based tolerance separately for each larger kernel. The dedicated recovery mode leaves the ordinary control and tune selection unchanged.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Original = 'artifacts/gpu-application/fashion2048-f7db3112ea03462f9d126743fffc4f92'
$Recovery = 'artifacts/gpu-application/fashion2048-recovery-' + [guid]::NewGuid().ToString('N')
& $Python -m gpu_application.run --mode recovery --case fashion2048 --plan
& $Python -m gpu_application.run --mode recovery --case fashion2048 --recovery-source $Original $Recovery
& $Python -m gpu_application.run --mode verify --case fashion2048 $Recovery
```

If interrupted, clear any STOP file in the new directory and rerun the recovery command with --resume. The original remains the failed control. Recovery snapshots the checksummed fixture into a new directory and records actual native norm estimates, endpoint metrics and eigenpair exports.
