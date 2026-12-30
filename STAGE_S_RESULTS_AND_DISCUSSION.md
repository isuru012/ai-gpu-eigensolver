# When is it worth doing more work in single precision?

Stage S screened 13 precision schedules on one RTX 3060 Ti. **Every export passed**, including all warmups. The selected schedules reduced the registered cost on the larger problems and lost time on the smallest ones. For 4096 rows, eight more mixed iterations sometimes saved enough expensive double-precision work to pay for themselves. That observation motivates a separate experiment. [Independent audit and reproduction commands](STAGE_S_INDEPENDENT_AUDIT.md).

## Endpoints and estimates

Solver time includes synchronized solve, monitoring, repair, restart and shared solver telemetry. Upload-through-return includes input transfer and returning the outputs to the host. Valid time adds independently timed CPU export read and numerical verification to upload-through-return on valid calls. It excludes process and fixture preparation, staging, queueing and file handoff. It is the registered sum of measured intervals. Using the full protected session as the denominator would answer a different deployment question.

For each matched cell divide the M0 median by the policy median of three measured calls. Average log ratios within dimension, then equally across dimensions and exponentiate. Thus 4096 receives one third despite eight cells versus two each for smaller sizes. Only wide/wide was tested below 4096. [Full unrounded estimates](stage_s_results/speedups.csv).

| Policy | Solver × | Upload through return × | Valid × | Valid 512 × | 2048 × | 4096 × |
|---|---:|---:|---:|---:|---:|---:|
| M0 |1|1|1|1|1|1|
| F8 |1.1055|1.0990|1.0976|0.9663|1.0800|1.2670|
| F17 |1.3030|1.2848|1.2657|0.8644|1.2466|1.8816|
| F25 |1.0832|1.0731|1.0717|0.6548|1.0192|1.8441|
| M3a |1.0117|1.0071|1.0110|0.7295|1.0334|1.3709|
| M3b |1.1459|1.1379|1.1303|0.8407|1.0728|1.6011|
| M3c |1.1839|1.1720|1.1681|0.7914|1.1407|1.7654|
| M3d |1.2178|1.2005|1.1945|0.8423|1.1558|1.7509|
| M3e |1.1278|1.1166|1.1127|0.7268|1.0886|1.7409|
| M3f |1.1830|1.1702|1.1598|0.8282|1.0868|1.7334|
| Pair2 |1.1994|1.1866|1.1740|0.9163|1.1245|1.5704|
| Cold17 |0.6835|0.6872|0.7006|0.5790|0.6868|0.8646|
| Cold2 |0.6115|0.6153|0.6328|0.5420|0.6210|0.7528|

### Robustness of selection

Both nominated methods cleared 36/36 measured calls. Their worst single-cell speedups were 0.810 and 0.799. At 4096 all F17 cells fell between 1.727 and 2.131 and M3d between 1.586 and 1.943. Across four [leave-one-spectrum-out analyses](stage_s_results/sensitivity.csv) dropping both starts of one 4096 spectrum, F17 stayed first among fixed schedules (1.254–1.276), M3d among monitored schedules (1.184–1.206). M3c slightly exceeds M3d at 4096 alone. The aggregate registration governs. Small differences between monitored methods remain uncertain.

Across eight 4096 cells the medians of cell medians in milliseconds (solver, upload through return, valid) were M0 (437,454,479), F17 (222,238,259), F25 (224,239,259) and M3d (235,251,271). Pooling times obscures the F17/F25 reversal. Ratios of these summaries differ from paired geometric means. Median allocator peaks rose from about 140 to 205 MiB for mixed paths. Two resident operator precisions trade memory for potentially cheaper dense products. These measurements include neither total board use nor an operation-level causal decomposition.

### Recovery and monitoring

Warm restart reuses the approximate block after QR and discards search history. Cold restart spends the same prefix then starts FP64 from the original block. Matching prefixes make the measured 4096 cold/warm ratios of 2.176 (Cold17/F17) and 2.127 (Cold2/M3b) particularly informative. The cold controls are slower than M0. This supports preserving progress. It does not measure the switch-point principal angle directly.

M3a/b/c/d check every 1/2/5/10 iterations. Their median check counts at 4096 were 20.5/10.5/4.5/2.5. M3e uses stagnation, M3f adds a floor check and individual discrepancy test, Pair2 tests individual discrepancies every other step. Monitoring incurs accurate products and host decisions while also changing switch dates. The data cannot isolate a price per check. All returned valid so no reduction in final failure rate can be demonstrated. Speedups have a size dependence consistent with amortizing fixed repair, conversion and synchronization costs.

### Post hoc contrast and uncertainty

[Matched table](stage_s_results/crossover.csv) and [theory and rival explanations](SPECTRAL_GAP_SWITCHING_INVESTIGATION.md). Across all 13 methods F17 was fastest in 4/4 wide working-gap cells and F25 in 4/4 narrow ones. F25 took 11.60% more time and 6.71% less time respectively. The latter corresponds to about 1.072× throughput relative to F17. Timing ranges overlapped in one of eight cells. The two paired start/orientation draws recur across spectra. Three timings describe machine variation only. No independent-sample p-values, binomial success claims or population confidence intervals are justified. Winner selection and subsequent exploration can exaggerate effects.

## Figures

Each sheet provides four panels. Performance profiles give equal weight to every cell, unlike nomination. Within-cell ranges show timing dispersion. Step traces show internal working residuals.

- [Dimension, policy, spectral contrast and crossover — PDF](stage_s_results/performance.pdf) · [360 dpi PNG](stage_s_results/performance.png)
- [Finishing steps, recovery, checks and histories — PDF](stage_s_results/switching.pdf) · [360 dpi PNG](stage_s_results/switching.png)
- [Accuracy, memory, dispersion and profiles — PDF](stage_s_results/reliability.pdf) · [360 dpi PNG](stage_s_results/reliability.png)

## Dissertation contribution and novelty assessment

Phase 1 separated operational completion from scored correctness. Phase 2 motivated conditioning-aware diagnostics. Stage S contributes a matched, independently checked decomposition of when preserving low-precision progress pays, including counterexamples to uniform speedup and a measurable change in the marginal value of eight mixed steps. No evidence here establishes a new convergence law, first use of mixed precision, superiority of feedback conditions or a need for AI. A stronger contribution would be a prospective test separating local spacing from tail shape and showing whether a cheap observable improves valid time over strong fixed rules on new matrices. [Stage C](STAGE_C_CONFIRMATION_PROTOCOL.md) confirms only the two registered nominees. [Stage G](STAGE_G_PROPOSED_PROTOCOL.md) remains a proposal.
