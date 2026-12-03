# Main LOBPCG experiment registration draft

Status as of December 1, 2026. This is a proposed exploratory campaign. The certified feasibility work is archived separately and contributes no main observations. Main enrollment requires approval, a main reference, and the isolation and holdout gates below.

## Experimental unit and contrast

Use three independent paired trajectories, one per condition per pair, for 60 proposal slots. Each trajectory starts from the same vendored solver in a clean, isolated context. Keep gpt-6.2-sol, medium effort, Codex CLI 0.172.0, ephemeral invocations, the registered MXC backend, disabled outbound sandbox networking and disabled external tools. Match prompts, proposal and GPU budgets, archive access and code review. Arms differ only in the released feedback fields. A receives build and raw execution status and synchronized timing for measured attempts without validation filtering. B receives the same fields plus the registered private CPU and GPU accuracy diagnostics and native convergence metrics. Keep eligibility, rankings and holdout data outside both agents' accounts.

The trajectory is the unit of replication. Three pairs fit the existing preregistration outline and measure feasibility across fresh optimization histories. With only eight sign assignments even a unanimous paired difference cannot provide a two-sided exact p-value below 0.25. Report exploratory effect estimates and paired outcomes. A confirmatory expansion needs its own prospective sample-size and budget decision. Repeating a kernel call does not add independent trajectories. Kalibera and Jones explain why measurements must account for each random level of an experiment in Rigorous Benchmarking in Reasonable Time, ISMM 2013, DOI 10.1145/2464157.2464160. [Author manuscript](https://kar.kent.ac.uk/33611/).

Generate a concealed, reproducible schedule before slot one. Randomize which isolated account receives each condition within each pair if account-bound differences can be neutralized and the new mapping has passed ACL checks. Otherwise retain the existing account-condition mapping and report account confounding. Alternate which condition runs first across slots and reverse the starting order across pairs as evenly as three pairs permit. Run GPU jobs serially. Use no earlier pilot outputs or previous trajectories as agent input. Ephemeral sessions alone cannot ensure independence because an account may read its earlier workspace. Verify denial of prior trajectory source, transcript and feedback files before opening each fresh trajectory.

## Workloads and numerical rules

| Use | Workload | k / width | Initialization and timing |
| --- | --- | --- | --- |
| Development | Archived 128×128 Dirichlet grid, smallest end | 17 / 28 | Seeds 71, 72. One warm-up and three measurements per seed. |
| Development | Archived centered Fashion-MNIST kernels, n=2048 and 4096, largest end | 8 / 13 each | Same starts and measurement schedule. |
| Sealed holdout | 112×136 Dirichlet grid with positive gap after k | 17 / 28 | Two private committed starts and the same timing schedule. |
| Sealed holdout | Fresh Fashion-MNIST training draw, n=4096, disjoint from the development prefix | 8 / 13 | Two private committed starts and the same timing schedule. |

Holdout sizes and widths use the existing generator. They vary geometry or actual data while retaining the operational regime. The two public development starts test sensitivity to initialization. The three measurements estimate within-launch timing scatter at bounded cost. Seal the existing generator's outputs outside agent identities before any trajectory and verify archive paths and the digest. Keep the already analyzed 8192 runs as historical evidence.

Use the certified FP64 no-grad ortho invocation, the original operator and spectral end, no shift or preconditioner, a 900-step cap, and the exact registered per-matrix native tolerance. The independent gates are maximum absolute residual <= 1e-7, maximum absolute eigenvalue error <= 1e-5 and Frobenius orthogonality error <= 1e-8, plus the existing broker's required native convergence count. These are inherited provisional study criteria. Log scale-aware backward error and cluster-aware subspace diagnostics without adding thresholds. Duersch et al., 2018, Sec. 4.3, Eq. (9), DOI 10.1137/17M1129830 motivates the backward-error form. [Paper](https://arxiv.org/abs/1704.07458).

Public invocation note for BOTH arms before every slot. The harness supplies a non-null tracker to record iteration and converged-column counts and check cancellation about every quarter-second. It runs after each solver update, including the first. The tracker does not change the numerical state or stopping rule. The working-block count may exceed k. A branch requiring tracker=None is inactive in this benchmark. Preserve the tracker, solver arguments and iteration records. This note addresses the inactive pilot B branches without modifying either candidate. Publish the same note with both prompts and retain its hash.

## Measurement, selection and failure rules

Synchronize before and after solver timing. Also report upload-through-host-return time and separately account for staging, validation, wall-clock and worker GPU-stage budget. Qualify every warm-up and measurement. Record actual iterations, residuals, warnings, memory, clocks where observable, exact workload hashes and all attempts. Establish the editable reference with the main schedule before any proposal. Existing pilot rows identify one start and two measurements on a different launch schedule. Preserve them for context but do not splice them into the new main timing reference.

Within a trajectory, nominate using the existing development rule. Only all-valid proposals are eligible. Rank by geometric mean of per-workload median upload-through-host-return ratios against the editable main reference and prefer the baseline on a tie. Freeze the nominee or baseline fallback before opening the holdout. Run each unique planned nominee identity at its balanced prespecified position, including the baseline control. If multiple trajectories nominate the baseline, retain their separate trajectory outcomes and report any shared control explicitly.

Primary reliability outcome is whether the final nomination passes every sealed check, reported by paired trajectory and with baseline fallbacks shown. Report eligible-proposal fraction and per-workload validity coverage as secondary outcomes with failures retained in denominators. Summarize speed only on comparable valid paired solves. Report per-seed run medians and dispersion, paired log time ratios and trajectory-level summaries. Show failures explicitly instead of imputing finite times or dropping a whole unsuccessful trajectory. Keep the paired valid-time subset identifiable as conditional on validity. Distinguish holdout fallback from observed candidate success.

Record a startup timeout such as B1 as infrastructure NOT_RUN, not as numerical failure. Preserve its slot and all scheduled rows. Do not retry a begun model call or overwrite an attempt. An interrupted slot is retained with the broker's recorded charge. An agent launch may restart once only if no slot was created. Worker startup exits before any solver execution must be reported separately by condition. If repeated startup trouble compromises matched exposure, pause both arms and report the operational deviation. Compile, runtime, native convergence and independent numerical failures each retain separate states. Perform equivalent review of both arms before execution. CPU numerical smoke verdicts remain private and do not gate raw GPU timing.

## Counts, budget and approval

- 3 pairs × 2 arms × 10 slots = 60 planned AI proposals. A maximum 900 seconds per invocation gives 15 hours of generation ceiling. Pilot generation times of 65–148 seconds imply roughly 1.1–2.5 hours at comparable behavior. Track actual tokens and elapsed time. Matching time caps is not matching token counts.
- 3 workloads × 2 seeds × 4 calls = 24 planned CUDA calls per proposal. Up to 1,440 development attempts, including 360 warm-ups. Six arm budgets of 1,800 seconds cap aggregate candidate GPU-stage elapsed time at three hours, excluding staging and integrity checks.
- Main reference costs 48 calls across upstream and editable. Two holdout workloads × 2 starts × 4 calls × up to 7 implementations gives at most 112 final calls. Overall envelope 1,600 CUDA calls, plus 60 CPU smokes. No feasibility run is repeated.
- Reserve roughly one supervised workday for generation, serial worker validation and source review, with substantial uncertainty. At roughly 30–45 seconds of worker GPU-stage time per normal proposal the development GPU stage alone is about 30–45 minutes. The live feasibility reports show startup, hashing and missed prompt delays can dominate. Report actual campaign wall time and overhead separately.

The prepared launcher keeps the original three-credential session and exposes the main reference phase. Once this design is approved, call the launcher below from elevated researcher PowerShell with the explicit reference switch. Make a fresh private output root. The main reference is not the main trajectory launch authorization.

```powershell
.\ai_lobpcg\Start-ResearchSession.ps1 -Private ('C:\LOBPCG-Pilot\private\main-' + [guid]::NewGuid().ToString('N')) -MainProtocol -RunMainReference
```

The holdout and execution schedule are registered. The private state helpers enforce immutable proposal intent, runtime-only packet allowlisting and six valid source-bound nominations before final evaluation. Both offline MXC probes denied synthetic earlier-trajectory records. The proposed main adapter adds the common tracker note and a denial list for prior workspace siblings. These parts still require integration and an end-to-end test under the actual launch controller. Main agent launches remain gated. Keep the historical certificate and archive unchanged.

## December 1 reference and registration evidence

The fresh main reference passed all 48 calls, with 12 warmups and 36 measured calls. Both implementations operated as LobWorker, matched iteration counts, and passed the paired comparison. The maximum absolute residual was 2.232869364629271e-8. Editable/upstream paired median synchronized solver time ratios were 0.990 for the grid, 0.995 for Fashion 2048 and 0.990 for Fashion 4096. No timing review was flagged. The runtime pin, all 19 validator hashes and the manifests verified.

Main certificate SHA-256 is 28d7eee0290fc9b4e5e7aeae9399dac83ea68962b0dbf8fb1e39134af5c0a93f. The private reference directory is main-reference-81177ad5cc97436da92643b8a71d31a1. Registration SHA-256 is fb6c1d96b242d0200b8c4b27c0ff25e360eec6d2812278304e9a5aaf4c6016cb. Holdout commitment is f609091ccf5196c715509178c46d6a61301ad7e1e1645cae1c629dd030ca6f35.

The non-GPU suite passed 69 tests and six subtests. Both account-local MXC probes denied seven protected targets and permitted the workspace canary. The prior pilot and all earlier evidence remain in place. No experimental proposal was launched. The complete campaign remains disabled until the launch controller, exact adapter profile, and interruption/resume path pass an end-to-end test and the researcher approves the campaign.
