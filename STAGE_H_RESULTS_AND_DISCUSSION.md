# Stage H — Transfer across dense and sparse workloads

**Independent audit passed for 80/80 calls.** The 20 complete batch manifests cover 20 warmups and 60 measured solves. The archive includes the four verified Fashion-MNIST 2048 M0 receipts recovered after the original broker failed to assemble results. The original partial manifest, error and registration are preserved. The continuation registration and every batch were checked against the pinned input and solver identities, runtime receipts, 19 validator fingerprints, reservations and original receipt bytes. The protected runtime files were reverified separately. The application validator was rerun, and residuals, eigenvalue errors, orthogonality, normalized backward errors and principal angles were independently recomputed using the CPU references.

| Maximum across 80 calls | Observed | Gate |
|---|---:|---:|
| Absolute residual | 7.3824e−8 | 1e−7 |
| Absolute eigenvalue error | 6.8212e−13 | 1e−5 |
| Frobenius orthogonality defect | 7.3151e−14 | 1e−8 |
| Normwise backward error | 4.9217e−9 | Diagnostic |
| Sine of largest principal angle | 3.8638e−7 | Diagnostic |

Native converged counts were 8 on 52 calls, 9 on 16, 11 on eight and 12 on four. Eight pairs were requested. Every batch passed. Sparse invariant-check warnings were recorded on eight calls. There were no missing, timed-out or numerically invalid calls. All methods had one fixed input and initial block per workload.

## Performance

Each cell is the median of three measured calls. Each aggregate is the geometric mean of matched M0/method median ratios with equal workload weight. Valid time adds independent CPU reference checking to upload-through-return time. Kernel preparation, process startup and runtime inventory checks are outside the three reported clocks.

| Mode | Solver × | Upload through return × | Valid × |
|---|---:|---:|---:|
| M0 | 1.0000 | 1.0000 | 1.0000 |
| F17 | 1.0741 | 1.0529 | 1.0322 |
| F25 | 0.9287 | 0.9204 | 0.9105 |
| M3d | 0.9731 | 0.9499 | 0.9310 |
| Registered size rule | 1.1706 | 1.1450 | 1.1286 |
| Retrospective best observed | 1.2022 | 1.1759 | 1.1579 |

The size rule routes only Fashion 8192 to F17. The retrospective benchmark reuses the best valid-time cell on each workload. It picks F17 on Fashion 8192, F25 on thermal1 and M0 elsewhere. The retrospective selection uses the same measurements it scores. Both derived rows reuse archived calls. Their difference is a target for transfer evaluation on fresh fixtures.

| Workload | M0 ms | F17 ms | F25 ms | M3d ms |
|---|---:|---:|---:|---:|
| Fashion 2048 | 99.74 | 133.73 | 176.74 | 106.18 |
| Fashion 8192 | 790.67 | 431.88 | 484.30 | 472.93 |
| Grid 48×60 | 563.52 | 600.72 | 604.54 | 740.27 |
| thermal1 | 1851.27 | 1713.08 | 1628.50 | 2232.77 |
| Controlled 512 | 81.78 | 96.59 | 127.61 | 115.89 |

### Reading the phase evidence

- **Fashion 2048.** M0 needed 11 FP64 steps. F17 and F25 both needed three finishing steps, so the eight extra mixed steps in F25 added about 42 ms with essentially unchanged finishing time. M3d switched at step 10 with one check and took 90.31 ms in the solver versus M0's 91.45 ms. Those are close on this fixed input. The recovered M0 CPU validation median was 3.97 ms versus 11.43 ms for M3d in the campaign. The apparent M0 lead in valid time therefore mixes validation from two occasions. On the original comparable solver and upload-through-return clocks the median ordering narrowly reverses for this pair. Do not infer superior numerical efficiency here.
- **Fashion 8192.** M0 required 12 steps and took 671 ms. F17 spent 127 ms mixed, 2 ms in repair and 176 ms in three FP64 finishing steps. The resulting 305 ms solver median and 432 ms valid median both favor F17. F25 also finished in three but spent 186 ms mixed. M3d switched at step 10, checked once and finished in four steps. It saved mixed time against F17 but spent approximately 49 ms more finishing. Upload/return and CPU validation reduce the apparent benefit at the application boundary.
- **Grid.** M0 finished in 139 steps. F17 took 17+125 steps and F25 25+118. Mixed-phase time of 74 or 108 ms plus repair exceeded the reduction in FP64 phase time. M3d took 130+38 with 13 checks and cost 730 ms in the solver versus M0's 554 ms. The data show reduced finishing work alongside increased solver time.
- **thermal1.** M0 took 133 steps. F25 took 25+93, whereas F17 took 17+107. The 14 fewer FP64 steps reduced measured finishing by about 196 ms against about 114 ms more mixed time. M3d took 150+6 with 15 checks and added roughly 379 ms of solver time relative to M0. This sparse case benefits from the fixed switch and falls outside the current size rule. Sparse workload performance cannot be inferred from dense dimension alone.
- **Controlled 512.** M0 took 18 FP64 steps. F17/25 each finished in four steps, but even F17's mixed prefix cost about as much as the entire M0 solver. M3d took 20+4 with two checks. Short FP64 solves give overhead little time to amortize.

Phase medians are computed separately and therefore need not sum to the solver median. The restart field includes repair and synchronization around the warm restart. It ranges from about 1 to 6 ms here. If sparse indices, conversions, small projection kernels or host synchronization explain part of the timings, Stage H cannot quantify each. Its evidence consists of synchronized phase intervals and counts. Stage I directly measures representative operations to test these explanations. Maximum allocated memory was about 785.5 MiB at Fashion 8192 and 187.6 MiB for thermal1. These are PyTorch allocator values, not total board use.

## Scientific limits and conclusion

The observed trade-off depends on the cost of replacing the remaining FP64 work. F25 gains on thermal1 with fewer total steps, but the eight additional mixed steps buy no finishing progress on the dense kernel cases. Earlier synthetic advantages generalize to one large dense kernel and one tested sparse matrix. The registered size rule captures most of the observed improvement. A useful adaptive model must recover some of thermal1's advantage while avoiding the grid and small-dense penalties. Stage H has a correctness ceiling and cannot establish a reliability benefit for monitoring or generalization across families. Error maxima, timing ranges and individual calls are available for audit. No uncertainty interval over repeated GPU calls is a population interval.

A same-fixture cost replay estimated FP64 step cost from each workload's M0 phase, mixed step cost including its average conversion share from F25 and repair cost from the archived warm restart. With the observed finishing counts supplied as labels, it chose the same M0/F17/F25 assignments as the retrospective benchmark on all five workloads. This checks the cost accounting. The replay uses work counts that a deployed rule must predict, so it supplies no held-out result. Stage I measures the constituent operation costs separately. [Cost replay table](stage_h_results/cost_replay.csv)

~~~powershell
.\.venv\Scripts\python.exe -B -m stage_h_results.audit
.\.venv\Scripts\python.exe -B -m stage_h_results.figures
.\.venv\Scripts\python.exe -B -m stage_h_results.cost_replay
~~~

[Recovery provenance](STAGE_H_BROKER_RECOVERY.md) · [Calls](stage_h_results/calls.csv) · [Cell medians](stage_h_results/cells.csv) · [Speedups](stage_h_results/speedups.csv) · [Figure PDF](stage_h_results/stage-h.pdf) · [360 dpi PNG](stage_h_results/stage-h.png)
