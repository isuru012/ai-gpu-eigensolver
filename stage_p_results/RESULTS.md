# Stage P audit and scientific interpretation

**Finding for supervisors.** Large single-precision matrix products were much cheaper on this GPU. The extra checks and the return to double precision spent part of that saving. On the smallest problem these costs dominated. At 4096 the fixed switch had the shortest instrumented span. We still need ordinary timing to know whether a user receives a verified solution sooner.

## Evidence integrity

[Audit script](audit.py) reads the archived data without taking a campaign lock or rerunning any solve. Reproduced Stage P registration 5033ed1212027e4a08a87ca6fa73c2893fcd3c980e8c18214567fd24265b935a against the private copy, configuration, code, pinned vendor and four generated payloads. All 12 reservations matched regenerated A, initial Gaussian block, exact spectrum and reference subspace hashes. All 12 terminal manifests passed file inventory and SHA-256 checks. All eight original qualification manifests and 16 earlier exports were already verified separately and are unrelated to the denominator here.

Each runtime receipt before and after matched 80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e, also confirmed by rehashing the protected deployment offline. The registered researcher validator fingerprints, LobWorker identity, GPU model, device, PyTorch revision and CUDA build matched. Payload identities are reproducible from reviewed code. Deleted temporary files cannot be re-observed. No cryptographic proof of hardware execution is implied.

All 24 calls returned, 12 warmups and 12 captures. Zero invalid, nonconverged, timed out, skipped or missing. The 12 warmup rows contain the one-cycle profiler warning. All captures have empty warning lists. Single-cycle scope was intentional. Every export passed the original checks plus separate CPU column products, sorted reference comparison, Frobenius norm and SciPy principal angles. Maxima across all calls:

|Metric|Worst|Acceptance|
|---|---:|---:|
|Absolute residual|8.730e−9|1e−7|
|Eigenvalue error|2.554e−15|1e−5|
|Orthogonality|1.092e−14|1e−8|
|Backward error|3.543e−9|diagnostic|
|Largest angle sine|1.526e−8|diagnostic|

All 12 Chrome exports, grouped shape tables, operand logs and histories were parsed. The registered reconstruction reproduced every saved result. A separate interval union reproduced active and uncovered duration. Captures contain 53,350 kernel events, 648 attributed operator calls and 83 accurate checks. Transfer coverage spans the warmup download and capture upload. It excludes the final capture download. Every operator had correlated device work and consistent input/output dtypes. IEEE backend requested, no autocast or forced TF32 override recorded. Operand types and correlated kernel names cannot certify every internal accumulation instruction. Memory values are from allocator receipts with reserved ≥ allocated and free-device preflight verified. They cannot be reconstructed as exact live process peaks from an incomplete allocation lifetime.

## Observations

Milliseconds. Active = union of GPU kernels and memory operations clipped to the solve. Wait = union of CUDA synchronization API intervals inside the span. Wait only = that union outside recorded GPU activity. Neither wait measure is additive to the span. Mixed + finish counts are solver steps, not the number of all operations in that dtype.

|n|Method|Steps|Checks|Span|Active|Uncovered|Wait|Wait only|Monitor|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
|512|M0|0+19|0|155.06|50.45|104.60|22.96|9.09|0|
|512|M3a|18+5|18|263.52|59.58|203.94|22.25|10.71|1.43|
|512|M3b|18+5|9|209.73|58.53|151.20|26.96|10.58|0.72|
|512|F17|17+5|0|186.40|54.94|131.46|24.18|8.86|0|
|2048|M0|0+21|0|232.80|140.58|92.23|41.57|7.82|0|
|2048|M3a|18+5|18|255.28|120.48|134.81|51.08|9.17|22.88|
|2048|M3b|18+5|9|248.64|109.23|139.41|43.45|9.34|11.66|
|2048|F17|17+6|0|249.74|112.87|136.87|45.93|9.47|0|
|4096|M0|0+22|0|466.695|362.87|103.83|113.39|7.76|0|
|4096|M3a|19+6|19|392.53|251.75|140.78|135.38|8.97|94.62|
|4096|M3b|20+5|10|332.07|197.76|134.31|91.01|8.70|49.80|
|4096|F17|17+6|0|269.19|149.93|119.27|50.52|8.22|0|

![Profile observations](profile.png)

**Two different crossovers.** In these traces active device work favours mixed methods already at 2048. At that size M3b saves 31.34 ms of activity but adds 47.18 ms of uncovered time. The instrumented span favours M0. At 4096 M3b saves 165.10 ms of activity and adds only 30.48 ms uncovered. The span ordering therefore changes between 2048 and 4096, which justifies testing the larger size. It says nothing definitive about the ordinary crossover point. One capture per cell, fixed execution order and no independent repetitions preclude confidence intervals or a production speedup claim.

**Attribution limits.** The extra time in the harness solver clock beyond P.solve was 2.026–3.175 seconds per capture, including profiler shutdown, aggregation, export and surrounding work. Uncovered time accounted for about 67–77% at 512, 40–56% at 2048 and 22–44% at 4096. It includes Python dispatch, launch gaps, synchronization and instrumentation. An unprofiled counterfactual is absent, so neither quantity equals causal instrumentation overhead. Despite long host waits, only 7.76–10.71 ms of synchronization lay outside recorded activity. Most waiting overlapped GPU work. Removing barriers could still change scheduling. These data do not establish synchronization as the dominant independent cost.

## How much faster are the matched products?

The [product table](products.csv) uses both input shapes and strides. Match each FP32 call to the median M0 duration for the same key. A repeated baseline median is not an independent observation. Each mixed capture lacks one matching M0 layout (the compact 26-column block). Coverage is 34/35 to 40/41 by count. The ratios below describe M3a. The two widths have different GEMM efficiencies.

|n|13 columns FP64 / FP32 µs|39 columns FP64 / FP32 µs|Median ratio|Ratio of matched sums|
|---:|---:|---:|---:|---:|
|512|50.63 / 8.70|185.19 / 13.87|5.89×|9.98×|
|2048|1237.39 / 90.05|2472.18 / 79.55|13.95×|20.94×|
|4096|4936.61 / 188.13|9854.77 / 334.95|26.44×|28.06×|

M3b medians were 5.92×, 13.94× and 26.34×. F17 gave 5.92×, 13.66× and 26.33×. The medians are plausible for these kernels. They weight frequent narrow calls heavily. The ratio of sums better represents this specific low-product mix but still omits the unmatched layout, changed iterations, conversions, high checks, restart and suffix. Kernel durations can include correlated ancillary operations. No blanket FP32 throughput ratio follows.

![Device and host attribution](attribution.png)

**Monitoring and recovery.** At 4096 a fresh eight-column check cost about 4.98 ms in either adaptive variant. The monitoring charges consume 36.2% and 18.1% of the estimated 261.53 and 275.79 ms gross matched-product savings. Those percentages are diagnostic, not paired solver savings. M3a→M3b saved 44.82 ms of device checks but also changed the switch and suffix. F17 avoided both monitoring costs and spent fewer total steps. Versus M3b it spent 10.20 ms more on the exclusive finish category, but saved 49.80 ms of checks and 15.05 ms of uncovered time. This explains much of its 62.88 ms shorter span. F17 was chosen around qualification switches 16–18 on closely related spectra. Its apparent strength may reflect this prior information. It was also last in each sequence.

At 4096 M3a and M3b respectively spent 9.86/10.39 ms on FP32 operator work versus 82.37/71.60 ms on exclusive finishing and 94.62/49.80 ms on monitoring. Even eliminating the FP32 product cost at unchanged other device work yields only about 1.04×/1.06× active-time ceilings. Prioritize check scheduling and recovery. A later switch traded one additional mixed step for one fewer high step here. At 2048 F17 needed six high steps versus five for adaptive. No universal rule follows. Investigate delayed or stagnation-triggered checks first. Selective columns might reduce arithmetic but introduce gathers and poor occupancy and can miss failures. The historical M3a/b histories support per-column diagnostics only at recorded checks.

**Memory.** Peak allocated at 4096 was 140.21 MiB in M0 and 204.80–204.82 MiB mixed. The extra FP32 operator requires 64 MiB and the FP64 original remains resident, explaining nearly all the difference. Reserved rose from 152 to 218 MiB. Peaks include temporary and profiler effects. The low copy remains referenced through finishing in the current prototype. Releasing it might reduce late memory pressure without reducing the earlier peak.

**What to test next.** Fixed switching could dominate when error floors recur predictably. Adaptive monitoring could help when progress varies with gaps and starts. Neither claim has been tested across independent spectra here. Use the prospective [Stage S amendment](../phase3_screen/PROTOCOL.md). Treat recovery validity, completed work and time separately. Avoid claiming a new algorithm or causal AI effect from these diagnostics.

## Reproduce without GPU

From the repository with the original private root available, run the following. Only the derived CSVs and figures are regenerated. The original registration and batches are read-only inputs.

~~~powershell
& .\.venv\Scripts\python.exe -B -m stage_p_results.audit
& .\.venv\Scripts\python.exe -B -m stage_p_results.figures
~~~

[Calls](calls.csv) · [Summary](summary.csv) · [Products](products.csv) · [Figure 1 PDF](profile.pdf) · [Figure 2 PDF](attribution.pdf).
