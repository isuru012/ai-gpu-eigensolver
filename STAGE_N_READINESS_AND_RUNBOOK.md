# Stage N readiness and manual operation

## Registered scope

The [Stage N proposal](STAGE_N_EQUAL_BUDGET_PROTOCOL.md) is implemented as a separate protected Windows campaign. Three independent matched blocks each give deterministic search, runtime-only AI, and correctness-aware AI eight slots. All conditions in a block receive the same two fresh development operators and starting blocks and the same twelve-policy menu. Each gets an equal maximum evaluation entitlement. Round order rotates across blocks and rounds. Sessions are ephemeral, while each arm receives only its own prior-round feedback within that block.

Fresh dense development sizes are 2048, 4096, and 4096, with different permutations, spectra and starts. The counterparts are an anisotropic diffusion fixture and two distinct layered diffusion fixtures. Fresh holdout uses dense 2048 and 8192, anisotropic 55×75 and layered 75×91 diffusion. The latter is a separable thermal analogue motivated by the difference between thermal1 and synthetic grids. These experiments cannot substitute for testing on an authentic independent thermal matrix. The existing analytically qualified Stage M fixture generator is reused with fresh recipes and seeds. No historical evaluation or sparse check fixture supplies development data.

The eight-slot deterministic queue uses a registered diversity-first order: R, F17, F25, K, then four adaptive configurations covering both cadences and upward cost margins. Both AI conditions can choose from the same twelve options, including M0, F8, F17, F25, frozen K-local, R and six M variants (cadence 5 or 10 crossed with added cost margin 0%, 10% or 25%). The deterministic method is a fixed structured heuristic with cost-based inner switch decisions. It is not exhaustive or an outcome-adaptive optimizer. Thus the deterministic comparison is with this specific heuristic and the frozen controls. The clean feedback-condition contrast is between the two AI arms.

M and R use the same block-local entry table. Entry is qualified only when both F17 measurements validly switch at 17 and their median valid time beats M0 on every development fixture of that family within the block. This Stage N routing fit is specified prospectively; it differs from Stage M's timing-range separation gate. Unseen families use M0. Final control R uses the pooled development table, while a nominated policy uses its own frozen block-local table. K-local is unchanged. Every call uses the independently verified protected worker, original source family, IEEE FP32 products in mixed intervals, FP64 state and finishing, the original 900 cap, native 5e-9, width 13 and eight smallest pairs. No proposal can modify solver code, validation, fixtures, runtime or thresholds. Runtime integrity and validator fingerprints are checked before and after each protected worker. The registered monitor cost multipliers affect only the trusted policy calculation.

## Feedback and isolation

Both agents see the same task description, bounded menu, Stage K-local cost vector, current block's public dimensions and families, and baseline-method clocks and execution receipts. Each round's own feedback is released only after the three slots have closed. Common fields are proposed policy ID, proposal disposition, workload, measured-call index, execution status, synchronized solver seconds and upload-through-return seconds. No validity-gated time, numerical verdict, GPU error text, ranking or selection decision appears in runtime-only feedback. Warmups are archived privately and excluded from feedback. Correctness-aware receives the same fields plus native count, total/mixed/FP64 steps, initial route, switch trigger, independent validation gates, residual, backward error, eigenvalue error, orthogonality, subspace error, error-to-gate ratios, FP64 monitor checkpoints and emitted forecast records. Absence of a forecast does not imply a zero error or a counterfactual finish measurement.

The launcher reuses the hash-pinned Stage J transport, MXC proposal adapter and one-session credential handling. The same Codex CLI 0.172.0, model gpt-6.2-sol, medium reasoning, ephemeral mode, disabled tools, disabled network in the sandbox, and empty MCP inventory apply to both conditions. Separate account workspaces and the private campaign ACL remain in force. Model-side sessions are ephemeral across slots and blocks. Tradeoffs cannot leak via peer transcripts, private validation, freeze records or holdout files. Stage N does not add paid authentication canaries. The adapter verifies account authentication status before each proposal. Existing authentication and the live Stage J-derived transport still require verification in the first approved Stage N session; no Stage N live traffic was used in preparation.

## Budget, accounting, and decisions

| Portion | Three-call batches | GPU call slots |
| --- | ---: | ---: |
| Development controls | 30 | 90 |
| Search, upper bound | 144 | 432 |
| Final evaluation | 56 | 168 |
| Total upper bound | 230 | 690 |

There are 72 immutable proposal slots with 48 AI invocations maximum and 24 deterministic selections. Each new accepted proposal reserves six GPU call slots. Every batch contains one warmup and two measurements. Duplicates within an arm and block consume one proposal slot and run zero GPU calls. The other arms do not share cached evaluations. Malformed responses, invalid IDs, authentication errors, transport errors and inference timeouts consume the slot with zero GPU evaluations. No automatic retries. A hard interruption before the response commits consumes that proposal slot at resume. A reserved GPU batch is never repeated. A trusted terminal exit can be replayed; no trustworthy exit yields a sealed unscored interrupted batch after supervisor confirmation. Unexpected integrity or broker exceptions require diagnosis before disposition. Execution failures are reported separately from skipped, invalid and nonconverged attempts. Final evaluation retains independently executed calls for each nominal policy, including matching policy IDs nominated by different arms.

Nominate by complete valid measurements on both development fixtures and lowest geometric mean of median valid-time ratios versus M0. Ties use earlier slot. If no candidate qualifies, freeze M0. Seal all 72 proposal manifests and nine nominations before extracting the holdout. Use matched per-fixture medians and independent search blocks as the primary comparison units. Positive evidence requires better held-out valid time for correctness-aware than runtime-only in at least two blocks, no material loss in the remaining block, and equal or better valid coverage. Use the larger within-cell technical timing range or 5% of the faster median as the materiality margin. Compare each nominee to the strongest frozen deterministic control as a secondary result. Negative means no material correctness-aware benefit under complete comparable coverage; adverse means materially slower valid time or worse numerical coverage. Mixed effects, substantial operational differences or missing comparisons are inconclusive. Report numerical coverage separately from proposal completion. Two repeats do not increase the number of independent fixtures.

Planning estimate is 38–77 minutes for 230 GPU batches at 10–20 seconds per batch, plus CPU validation, storage, broker startup and replay. If proposals average 90–180 seconds, inference adds 72–144 minutes. A 900-second proposal timeout gives a 12-hour inference upper allowance across 48 slots, excluding transport. A 300-second worker bound applies per batch. Live elapsed time and per-attempt latency, spend if known, and token receipts must supersede estimates. There is no cloud rental. The configured transport uses existing ChatGPT authentication, with no API-key billing integration. Incremental charges and subscription quota consumption depend on the account; the framework records unknown expenditure as null rather than inventing a rate or dollar amount. Record any actual charges from the provider ledger separately. Local electricity is GPU/host kWh times the applicable tariff. Estimate 3 GiB free GPU memory, 8 GiB free host memory, and at least 6 GiB disk after preparation, plus room for a second evidence copy. The live launch checks capacity.

## Manual PowerShell

Run from the research repository. The private runtime and account directories must already exist with the Stage J ACLs. Prepare takes the existing verified K-local receipt and creates a fresh private campaign. Plan has no inference or GPU solver work. Start and Resume prompt once per restricted account. Checkpoint copies an inactive campaign to a sibling under the same private ACL, verifies all files, and retains original evidence. For external backup, maintain equivalent access protections and restore the same absolute registration path.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Prepare
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Plan
# Only when ready to execute the registered campaign:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Start
# From another console to stop after the current operation:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Pause
# After the broker and all restricted processes have exited:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Checkpoint
# For an open GPU reservation only, after verifying all restricted processes exited:
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Recover -WorkerStopped
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Resume
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Verify
~~~

Do not manually edit a reservation, feedback packet, policy outcome or checkpoint to recover it. A pause waits for a safe boundary. A hard interruption may consume the current reserved slot or batch. Local session paths contain private evidence and must never be uploaded to GitHub. Compact publication aggregates should report per-slot disposition, unique configurations, GPU allocation and observed calls, measured valid coverage, solver and end-to-end time, inference wall seconds and available provider usage.

After independent verification, export compact researcher-side CSVs into a new directory. Verify and redact publication copies before sharing them.

~~~powershell
& './.venv/Scripts/python.exe' -B -m stage_n.export 'C:/LOBPCG-Pilot/private/phase3-stage-n-v1' 'C:/LOBPCG-Pilot/private/phase3-stage-n-v1-tables'
~~~
