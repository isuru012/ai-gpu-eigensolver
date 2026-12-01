# Research session launch verification

The researcher launcher completed one verification session with the three initial Windows credential entries. It reused the credentials to launch both restricted agents and one protected CUDA worker. No additional Windows password entry was needed. The earlier live CPU session verified reuse across both upstream and editable worker launches.

Both agents authenticated from their existing Codex contexts and performed an AI-generated edit on a harmless workspace file. The registered MXC permissions denied reads and writes to the five tested protected targets. Outbound TCP failed under each sandbox after passing the direct control, and neither tested token environment variable was present. The canaries did not use actual solver source or consume proposal slots.

One FP64 solve on the 48-dimensional diagonal smoke fixture ran on the RTX 3060 Ti under the actual LobWorker account. It converged in 60 iterations with four native converged pairs. Independent validation passed with maximum absolute residual 3.019104853194226e-9, maximum absolute eigenvalue error 7.549516567451064e-15, Frobenius orthogonality error 3.951686886284444e-15, and subspace sine 4.094428332021483e-10. Its synchronized solver time was 0.4051 seconds and is a launch diagnostic. The GPU baseline was not rerun.

The runtime-v2 manifest and all 19 validator hashes matched the certified baseline. The worker and its job directory were gone after exit. The CUDA smoke ledger, its enclosing verification bundle, and the historical baseline manifest all verified. The private verification directory is session-verification-81ea665c6cd141179d24dc7c5514732e. The enclosing manifest SHA-256 is e062cf26b1e3e469fc6a12e585c7279459ca49c2fd50fc1f5c0608b21203209c. The non-GPU suite passed 65 tests and six subtests.

## Readiness boundary

The one-command session, three credential prompts, registered MXC isolation, named-pipe worker launch and restricted GPU execution are verified. See PILOT_WINDOWS.md for the startup and fail-closed resume commands. Resume revalidates the baseline and prior ledgers and collects credentials again after a full process exit. The new resume path has not been tested by interrupting a live candidate.

The submission menu still uses the feasibility protocol. The main protocol uses seeds 71 and 72, three measured repetitions, ten proposals per arm, and an 1800-second GPU budget, while the existing certificate identifies the feasibility protocol. A separately approved main-mode registration and a reference compatible with its exact protocol are required before main submissions. Preserve the current certificate, the existing feasibility evidence and the holdout boundary. No main run or Git operation was performed.
