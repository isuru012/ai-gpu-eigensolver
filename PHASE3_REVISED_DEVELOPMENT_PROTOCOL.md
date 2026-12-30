# Phase 3 development revision • proposed, not registered

[Qualification audit](phase3_review/QUALIFICATION_AUDIT.md) • [design](phase3_review/design.json) • [policies](phase3_review/policies.py) • [profiling payload](phase3_review/profile_payload.py)

**Decision.** Defer the old 192-call development schedule. Preserve it and the qualification unchanged. First measure whether reducing check frequency can plausibly pay for restarting. M1 and M2 remain historical negative controls, excluded from this specific screen because the two 900-step trajectories cost seconds and do not identify monitoring overhead. No new GPU run or AI search authorized.

## Mathematical contrast

For each requested column let hᵢ = ‖Axᵢ−λᵢxᵢ‖₂ in FP64, gᵢ = ‖rᵢ,high−rᵢ,working‖₂. A block comparison max g ≥ max h implies some column satisfies gᵢ ≥ hᵢ, but the converse fails. Example h=(1e−3,1e−7) and g=(1e−8,2e−7) gives block ratio 0.0002 while column two has ratio 2. The largest h need not occur on the column with the largest g. Only block maxima were saved. One cannot establish which column first crossed or retroactively measure false negatives.

Compare a guarded per-column rule with block monitoring at the **same frequency**. Use

    scaleᵢ = (A_est + |λᵢ|) ‖xᵢ‖₂
    γₙ = n u64 / (1 − n u64)
    qᵢ = gᵢ / max(hᵢ, γₙ scaleᵢ, tiny64).

Escalate if any qᵢ ≥ 1 and that same gᵢ ≥ 1e−7. The second condition is a materiality guard tied to the public absolute limit. It may miss accumulated smaller discrepancies. The scaled denominator is a heuristic noise guard, not a rigorous error bound on cancellation. A_est is the initial-block norm estimate, not a hidden eigenvalue. Check finite quantities and positive scales, treat a nonfinite diagnostic as a recorded failure, and never silently replace NaNs. Record raw column norms at checked steps for later analysis. Small, already accurate columns can otherwise force an early restart. Ratios carry no proof of eventual divergence. Use matched prefix comparisons and count early warnings, delays and valid costs. Diagnostic prediction needs untreated histories. No inference from successful rescues alone. See [error model](PHASE3_MATHEMATICAL_FOUNDATION.md).

## Arms and hypotheses

Lock FP64 authoritative inputs, 8 smallest, block 13, unpreconditioned ortho, IEEE FP32 products, tracker, 5e−9 native tolerance and 900 cumulative steps. One switch at most. Native stop or half budget always escalates if still mixed. All calls, including warmups and captures, require the original external [FP64 validator](phase3_mixed_precision/study.py) and final native convergence. No candidate sees private references. M0 remains pure FP64. Keep the original M3 measurements separate from M3a, whose telemetry is different.

|Arm|Decision|What it tests|
|---|---|---|
|M3a/b/c/d|Original block trigger at positive multiples of 1/2/5/10|Cost versus missed crossings. For a persistent signal detection lag is at most 0/1/4/9 steps. Transient crossings can be missed entirely.|
|M3e|Check only if max working residual does not fall over two steps|Reject isolated one-step oscillation as sole evidence. Two-step comparison can still trigger on oscillation. Apply block rule at checks.|
|M3f|Same stagnation check or max working residual ≤ FP32 epsilon × A_est, then use guarded column rule|Check near an estimated noise scale (epsilon = 2u32), with a stagnation escape. Sensitivity to scaling remains testable.|
|Pair2|Every two steps, guarded column trigger|Contrast against M3b. This compares a combined ratio and materiality guard.|
|F8/F17/F25|Switch after 8/17/25 steps without fresh monitoring|Half, center and approximately 1.5 times the observed 16–18 step transition. Exploratory choices informed by qualification.|
|Cold17/Cold2|Same prefix as F17/M3b respectively, then FP64 from original X₀ with the same remaining steps|Value of preserving progress including QR cost. Cold2 denotes a two-step check cadence, not a restart at step two.|

All experimental switches begin with FP32 products and FP64 vector state. The cold suffix discards the mixed results and uses the same original start. Compare both against M0 to quantify wasted prefix cost. Verify equal switch steps and identical input hashes before claiming paired recovery benefit. Cold restart and warm restart may reach different tolerances within the fixed remaining cap. Count that as an outcome. M3e/f add per-step scalar synchronization. M3a through M3d use one trigger scalar per check and defer vector transfer to the end. Capture telemetry costs separately. A speed difference versus historical M3 is not solely a frequency effect.

**CPU smoke evidence.** The new payloads passed the original validator in a one-thread CPU test at n=128 and start 171. M3a/b/c/d respectively switched after 17/18/20/20 steps with 17/9/4/2 checks. M3e/f both switched at 18 with one check. Pair2 switched at 14 after seven checks and needed five finishing steps. F8/F17/F25 needed 11/4/4 further steps. Cold17 and Cold2 needed 18 further steps versus four for their corresponding warm controls. This shows that retaining progress can reduce iterations on this CPU fixture, not how much GPU time it saves.

## Stage P • operation attribution first

Use one independent process per mode and size, one ordinary warmup then one dedicated instrumented capture. Modes M0, M3a, M3b and F17. Start at 512, then 2048 and 4096. Add 8192 only after a memory and host reference dry run. 24 calls plus optional 8. Reuse wide/wide diagonal construction, seed 171, orientation 317, width 13. Collect actual operands via torch.profiler with record_shapes and CPU/CUDA activities. Preserve Chrome trace and grouped operator totals for every profile. Inspect actual widths rather than assuming the upper bound of 39. Capture on a separate run, never include profiler or trace export time in performance results.

- Label by shape and trace context. Expect n×n by n×13 norm/residual applications, n×n by n×s projections with s varying as directions drop, n×n by n×8 fresh checks, s×n by n×s Gram, projected eigh, QR and rank SVD. Include strided views, allocator peaks, device copy kernels, aten::to, _to_copy, copy_, reductions, item, device-to-host transfer, cudaStreamSynchronize and API blocking. Check that CUDA events exist. Shapes alone cannot separate equal-shaped operations. Use the trace order and targeted ranges if ambiguous.
- Replay observed widths and strides with the [existing operation helper](phase3_mixed_precision/micro.py), separate FP32 resident product, FP64 resident product, full A conversion, downcast, product upcast and combined path. Add a standalone output upcast before replay. Use three warmups and 20 samples per shape, reverse order, record CUDA events and synchronized host medians. Do not add overlapping operator times. Check precision against FP64. This optional diagnostic is separate from solver-call totals.
- First-order break-even: sum of savings on replaced products must exceed matrix and block conversion, monitoring, host waits, QR, suffix and additional iteration costs. Measure the full solve as adjudicator. A larger matrix increases the savings opportunity **and** the cost of the extra FP64 check. It does not guarantee a crossover. The existing small cases cannot resolve that question.
- FP64 plus FP32 operator storage is 3/48/192/768 MiB at these sizes. At 8192 one host FP64 square is 512 MiB. Dense QR, eigenspace generation, LAPACK workspace and profiler retention may multiply that. Require ≥8 GiB host available, free VRAM exceeding max(2 GiB, 1.5 times prior measured peak scaled by n²), and ≥5 GiB free disk for captures, recalculating from the first trace before each expansion. These are proposed conservative guards, not hardware guarantees. Avoid storing multiple simultaneous traces in memory.

## Stage S • untimed diagnostics separated from performance

13 arms × 2 sizes (512, 2048) × 2 starts (171,172) × 4 calls (1 warmup + 3 measured) = 208 calls, 52 batches. Wide/wide gaps 0.1. Reuse orientation 317. Counterbalance with a seeded permutation and its reverse across starts, rotating by size. Use a single GPU. Report per-cell median upload through host return plus private FP64 validation, synchronized solver time, validity across every attempt, costs of failures, switch distributions, monitoring counts, stage times, peak memory and timing dispersion. Operational missingness remains separate. Require all measured calls valid for a paired speedup. Identify the best fixed and best monitored policy with full observed validity by minimum geometric mean of matched valid times relative to M0, ties by policy ID. Treat selection as exploratory.

## Stage C • conditional independent confirmation

Only if profiling indicates plausible benefit or a measurable reliability tradeoff. Freeze selected policies before new fixtures. Compare M0 and the two selected policies on 2048 and 4096, four crossed gap cells (0.1 and 0.0001 independently at 8/9 and 13/14), new orientation 318, starts 173/174, one warmup plus three measured. 192 calls, 48 batches. Report per-seed ratios, family worst cases, failure counts, spread and paired log ratios. A single new orientation does not support population-level significance. Repeats are timing replicates. Do not turn invalid output into a speedup. If the adaptive rule ties a fixed switch, prefer the simpler control.

**Envelope.** 424 calls or 432 including 8192, 112 or 116 protected batches. At the earlier Phase 2 staging-inclusive anchor of 52 seconds/batch, about 97–101 minutes before incremental profiling, large QR and solve costs. Re-estimate after stage P. Allow 300 seconds worker time per batch, about 9.3–9.7 hours in aggregate at cap, excluding startup and preparation. No paid AI. Stop on integrity, memory, fixture, profiler or transport failure. Preserve all failed rows. No GPU timing was collected in this revision.

**Implementation boundary.** [prepare.py](phase3_review/prepare.py) generates standalone adapter sources in memory with a frozen M0 digest check. [profile_payload.py](phase3_review/profile_payload.py) prepares collection on the second call only. No existing registered launcher supports these new files. Before execution create a separate approved broker registration and output root, archive development.jsonl, operations.json and shapes.jsonl before temporary cleanup, extend schedule and receipts validation, lock instrumentation cost and verify new integrity pins. Do not use the old Benchmark command. Proposed contribution is a measured map of when less frequent verification and retained progress offset precision conversion costs, including regimes where fixed switching wins.
