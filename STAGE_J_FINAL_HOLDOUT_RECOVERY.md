# Stage J final holdout recovery

The historical controller stopped while comparing the first staged fixture against its sealed source. All three original NPZ archives store the reference basis as `basis`. The two dense archives also contain `matrix`, and the sparse archive contains `indices` and `data`. All contain `initial` and `values`. The staged copy correctly calls the basis `vectors` to satisfy the validation contract. The historical equality check used the staged field name on both sides and raised the reported KeyError. The existing staged directory and its manifest are intact and retained. No final GPU batch was reserved or executed before the stop.

## Replayed history

| Record | Count |
| --- | ---: |
| Sealed proposal slots | 24 |
| Frozen nominations | 6 |
| Original FP64 reference calls, independently revalidated and valid | 24 |
| Scored development calls, independently revalidated and valid | 224 |
| Preserved executed calls with incomplete trust receipts, unscored | 4 |
| Total GPU calls accounted for before final evaluation | 252 |

Nineteen slots have evaluation outcomes, three are duplicates, and two have no valid submitted configuration after agent transport failures. The four unscored exports were recomputed against their archived input and compared with their original forensic metrics. They remain unscored. The frozen nomination rule was replayed. The sealed holdout commitment, payload sources, runtime and 19 validator fingerprints were checked. The original registration, evidence and controller files remain unchanged.

The separate `stage_j_final` continuation registers the correction prospectively. It uses the same controls, nominations, cost profiles, starting blocks, tolerances, schedule, budget and within-workload policy deduplication. The actual plan contains **21 unique holdout batches and 84 remaining GPU calls**, with 21 warmups and 63 measured calls. Including the four historical unscored executions, a complete run will account for 336 calls. Three workloads × ten reporting labels produce 30 report rows, with duplicate policies mapped to the original batch rather than rerun.

## Final session

From elevated Windows PowerShell as the registered researcher:

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File C:\Research\ai-gpu-eigensolver\stage_j_final\Resume-Final.ps1 -Stage Resume
~~~

The launcher replays readiness, then takes the three session passwords once. It exposes only the existing protected worker transport, with no proposal or authentication-canary path. Staging and all numerical validation remain researcher-side. The worker receives only the operator, initial block, registered solver payload and task, with the existing protected runtime. Progress includes batch counts, worker receipts and elapsed time.

Use the same script with `-Stage Pause` from a second researcher terminal to pause at a batch boundary. Resume uses the same command above. The controller scans the full final inventory before any GPU dispatch. It replays completed batches without running them again. An interrupted archive with trustworthy successful process exit, runtime/validator receipts and complete worker outputs can be validated and sealed on CPU. Missing or mismatched trust evidence blocks execution and retains the original reservation and scratch path. Pending staging directories are preserved; restaging from the sealed source uses no GPU budget.

After completion use `-Stage Verify` for read-only verification. The final report remains `final.json`, accompanied by `final-manifest.json` and the individual batch manifests. CPU transport tests simulate CUDA receipt fields and run the actual solver and independent validation on representative dense and sparse fixtures. No new GPU or AI calls were made during preparation.

## Offline readiness

Correction registration SHA-256: 5702ca817bda94980f1dc7816e9604769bb11a6efb1e7581af4c7ad178407182.

The Stage J regression selection passed 25 tests and 15 subtests, including the harmless named-pipe tests outside the desktop sandbox. The named-pipe tests timed out in the sandboxed run. A separate regression distinguishing a worker timeout from a numerically invalid export also passed. The runtime digest and all 19 validator fingerprints matched. No campaign or worker process was active at inspection. The holdout and private output directories retained FullControl denial entries for both agent accounts and LobWorker.