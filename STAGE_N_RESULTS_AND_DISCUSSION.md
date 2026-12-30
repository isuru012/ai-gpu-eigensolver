# Stage N results and discussion

## Dissertation finding

The comparison is **inconclusive under the registered criteria**. Correctness-aware and runtime-only agents nominated the **same configuration in every matched block**. Their 12 paired holdout solver payload hashes match exactly, and all returned results validated. The observed timing differences therefore cannot demonstrate that correctness feedback produced a faster policy. The correctness-aware arm also evaluated fewer distinct block-local configurations, despite receiving the same 24 proposal slots. This result gives no evidence of AI superiority over deterministic search.

## Independent audit and accounting

The audit matched the design and runtime commitments, six development and four holdout fixture manifests, all 72 slot manifests, 190 batch manifests, scope-limited broker receipts, regenerated solver payloads, nine frozen nominations and all 56 registered final cells. It compared the extracted holdout files byte-for-byte to the sealed archive. The auditor independently recomputed residual vectors, ordered eigenvalue errors, Frobenius orthogonality, backward errors and principal angles from every available eigenpair export, in addition to replaying the original trusted validator. Original runtime and validation clocks were preserved. No GPU inference or eigensolver runs were repeated.

| Portion | Reserved | Verified executions | Warmup executions | Measured executions | Valid executions | Unscored slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development controls | 90 | 90 | 30 | 60 | 90 | 0 |
| Search evaluations | 312 | 312 | 104 | 208 | 312 | 0 |
| Final evaluation | 168 | 165 | 55 | 110 | 165 | 3 |
| Total | 570 | 567 | 189 | 378 | 567 | 3 |

A further **120 of the 690 maximum slots were never reserved**. They correspond exactly to 17 duplicate and three failed proposals at six call slots each. The interrupted layered-thermal K control is a different accounting category. Its three reserved slots (one planned warmup and two planned measurements) have no trusted execution receipts or exports. The recovery evidence includes only preparation material, so these are unscored and are excluded from all performance and validity denominators. There is no evidence of an executed solve in this batch. All nine nominee cells on every fixture are complete. The K control has usable measurements on three fixtures and cannot enter the four-fixture complete-control ranking.

| Worst observed metric | Across 567 exports | Acceptance threshold |
| --- | ---: | ---: |
| Maximum absolute residual | 1.5243e-8 | 1e-7 |
| Maximum absolute eigenvalue error | 4.5519e-15 | 1e-5 |
| Frobenius orthogonality error | 5.6256e-14 | 1e-8 |
| Normalized backward error | 3.6585e-9 | Diagnostic |
| Largest principal-angle sine | 2.7281e-7 | Defined subspace diagnostic required |

All exports also passed native convergence and rank checks. This is 567/567 for **verified executions** and 567/570 expressed as **valid per reserved slot**, which includes the administrative loss. These denominators answer different questions. The observed data have a numerical-validity ceiling, leaving no measured advantage in avoiding failure.

## Equal opportunities and unequal realized evaluations

| Condition | Slots | Distinct block-local evaluations | Distinct menu IDs across blocks | Duplicates | Failed proposals | Search GPU slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 24 | 24 | 8 | 0 (0%) | 0 (0%) | 144 |
| Runtime-only | 24 | 16 | 7 | 6 (25.0%) | 2 (8.3%) | 96 |
| Correctness-aware | 24 | 12 | 7 | 11 (45.8%) | 1 (4.2%) | 72 |

Across blocks 1–3 the evaluated counts were 8/8/8, 6/6/4 and 4/4/4, respectively. Repeat IDs on different blocks can test different fixtures and are counted as distinct block-local evaluations. Duplicate IDs inside an arm and block did not execute again, and no arm received an extra slot. There were no malformed or out-of-menu proposals recorded. All three failed attempts are classed as transport or inference failures. The receipts contain a process exit code of 1 but lack the required authentication-status receipt, so they do not identify authentication failure as the root cause.

The early development conditions used shared controls and the same two fixtures within each block. The replay reconstructed the feedback history and compared the actual private request files to the registered allowlists. Runtime-only received measured execution status and solver/transfer clocks without validation, validity-dependent timing, numerical counts or peer history. Correctness-aware additionally received its own recorded numerical fields. The round release, isolated account receipts, frozen source pins and staged data flow match the registered path. The audit verifies these recorded packets and commitments. It cannot establish the absence of an unrecorded external disclosure.

The nomination file binds all 72 slot manifests and reproduces the valid-coverage, geometric-mean ranking rule from development data alone. Its timestamp follows the slot seals and precedes the holdout reservations. Byte-identical holdout restoration and the archived dispatch trace establish the recorded sequence. The timestamp and manifests do not cryptographically identify a person or prove that no person independently accessed the researcher-owned archive.

## Holdout performance

Each statistic below equally weights the four independent fixtures and uses the geometric mean of M0-to-nominee ratios of the two measured-call medians per fixture. Final repeats are independently executed technical measurements from one device, not additional workload or search units.

| Block | Deterministic solver / valid | Runtime-only solver / valid | Correctness-aware solver / valid | Correctness-aware vs runtime-only valid |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.313 / 1.289 | 1.279 / 1.260 | 1.270 / 1.248 | 0.991 |
| 2 | 1.245 / 1.223 | 1.284 / 1.262 | 1.304 / 1.282 | 1.016 |
| 3 | 1.320 / 1.299 | 1.292 / 1.271 | 1.331 / 1.308 | 1.029 |

The AI arms nominated M-5-25 in block 1 and M-10-10 in blocks 2 and 3, with identical trusted fitting within each block. The deterministic arm nominated M-5-10, M-10-0 and M-10-0. Five fixed controls were also scheduled. The strongest complete control by four-fixture valid time was pooled R at 1.182× over M0, ahead of F25 at 1.133× and F17 at 1.060×. K's 1.319× refers to its three available fixtures only, so it is not directly ranked against those four-fixture means.

On the dense 8192 fixture, all nominees delivered useful gains over M0. On the layered thermal fixture the pooled R median was 1.299 s and beat every nominee's point estimate. On the dense 2048 fixture F25 had the best point estimate at 0.306 s. On anisotropic diffusion the nominees cluster near the FP64-routed R median of 0.773 s and the best measured medians differ by small amounts. This is evidence that workload routing and switching can matter substantially, while the choice of feedback made no change to the nominated policies here.

The registered practical margin is the larger technical timing range or 5% of the faster median. Correctness-aware had no clear per-fixture advantage over runtime-only in block 1, and one in each of blocks 2 and 3. Both of those cells are the same layered holdout, running identical solver bytes across the two AI arms. Their different measured times therefore cannot be ascribed to a different precision policy. All three block-level point effects are smaller than 5%, and the experiment has unequal evaluation coverage across arms. Consequently the nominal two positive block directions do not satisfy a defensible material and policy-attributable success interpretation. No aggregate adverse numerical effect was observed. There is no significance or equivalence claim with three matched blocks and shared holdout workloads.

## Optimization effort and cost

| Condition | Proposal-provider wall seconds | Token receipts | Input tokens | Cached input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 0 | 0 | — | — | — |
| Runtime-only | 247.52 | 22/24 | 641,239 | 68,096 | 3,737 |
| Correctness-aware | 285.61 | 23/24 | 795,323 | 68,096 | 5,582 |

Token totals cover available receipts only. Cached input tokens are separately reported and should not be added to input totals without a provider convention establishing that they are disjoint. Provider wall time includes trusted proposal transport and authentication checks, so it is not a pure model compute time. Correctness-aware used about 38 more observed provider seconds and more recorded tokens despite obtaining four fewer evaluations. The data do not isolate whether the cause was increased numerical context, differences among requests, or operational variation. The campaign has no trustworthy per-turn monetary receipt. Financial expenditure is unknown, and no hypothetical token price was applied.

The 189 terminal dispatches recorded 9,960.3 s (2 h 46 min) total dispatch wall time, including protected worker transport and runtime integrity checks. Their protected worker interval totals 944.0 s. Summed original CPU validation intervals are 10.3 s. Adding the observed proposal-provider intervals gives about 2 h 55 min of recorded dispatch, proposal and validation time. This is an accounting sum, not the campaign wall clock. It excludes the interrupted batch's unknown duration, between-session idle time and unrecorded orchestration. The per-block CSV separates proposal, dispatch, solver and validation costs. Detected operational gaps leave possible extra costs unobservable.

## Launch provenance and interpretation limits

The archive establishes that a registered execution occurred, that a final control was interrupted, and that recovery produced the sealed terminal ledger. The researcher said they had not manually run Start before the existing ledger was discovered. There is no authenticated attribution of its original launcher in the retained evidence. Preserve that uncertainty and the original records. The limitation applies to operator provenance and session history; it does not erase the independently validated saved exports. Do not claim a supervised original start or impute missing execution times.

## Reproduction

Use the same absolute private archive path and fresh output directories. No inference or GPU activity is used.

~~~powershell
$P = './.venv/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $P -B -m stage_n.audit 'C:/LOBPCG-Pilot/private/phase3-stage-n-v1' artifacts/stage-n-audit-replay
& $P -B -m stage_n.analyze artifacts/stage-n-audit-replay artifacts/stage-n-analysis-replay
~~~

[Audit provenance](stage_n/audit-v1/provenance.json) · [Call data](stage_n/audit-v1/calls.csv) · [Paired payloads](stage_n/audit-v1/ai-payload-pairs.csv) · [Costs and usable budgets](stage_n/results-v1/budget-and-cost.csv) · [Holdout cells](stage_n/results-v1/holdout-cells.csv) · [Paired effects](stage_n/results-v1/paired-effects.csv) · [Holdout figure](stage_n/results-v1/holdout-valid-time.pdf) · [Budget figure](stage_n/results-v1/usable-budgets.pdf) · [Research synthesis](DISSERTATION_RESEARCH_SYNTHESIS.md)
