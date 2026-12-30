# Stage N offline verification record

The [readiness runbook](STAGE_N_READINESS_AND_RUNBOOK.md) and [proposed protocol](STAGE_N_EQUAL_BUDGET_PROTOCOL.md) cover the design, feedback allowlists, success conditions and manual operation.

- Private work directory `C:/LOBPCG-Pilot/private/phase3-stage-n-v1`.
- Prepared design commitment `040dcb87f4689d4b823abf7726591e5f20458b34005d3eb6e8fc715089d0215e`.
- Sealed holdout SHA-256 `16904829175a2d45b6d956b069138725b5e00a32e8b1627730ebcb91cc5fbbbd`.
- Development fixtures use 307,363,952 bytes and the holdout TAR uses 575,344,640 bytes. The archive remains closed to the controller, there is no execution registration, and no experimental slots have been spent.
- All three dedicated restricted accounts have inherited FullControl deny rules on the private campaign directory. The launcher performed no ACL changes. Runtime-v2 independently matched `80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e` and the researcher validator fingerprints matched the design.
- Windows PowerShell Plan and TransportPlan verified the committed inputs, budget and exact Stage J transport adaptation without credentials. The offline workflow tested all 72 slots through nomination and four-fixture holdout verification, including an interrupted proposal and GPU reservation. The fixture-worker tests used fake receipts or CPU arrays only.
- One full protected-runtime fingerprint took approximately 25.51 s under normal Windows execution and 176.38 s inside the managed tool sandbox. At two checks per GPU batch, the normal Windows observation implies approximately 3 h 16 min for integrity checks at the 230-batch ceiling, separate from the earlier 38–77 min GPU-batch or 72–144 min inference estimates. Together those assumptions give roughly **5–7 hours before additional validation, copying, launch and pause overhead**. Duplicates and invalid proposals can shorten GPU work, while authentication and timeouts can increase elapsed time. The pilot estimate is not a time guarantee.
- 690 is the maximum call count if all 72 proposal slots have usable unique policies and all batches run. It comprises 230 warmups and 460 measured calls. With no usable proposals, the 258 control and final slots remain scheduled. Live storage gates require 6 GiB available disk, 8 GiB host memory and 3 GiB available GPU memory. Retain separate space for private checkpoint copies.
- No GPU solver, paid resource, or AI inference started during preparation. The requested model ID, effort and local CLI are pinned. The provider may not expose an immutable model build or per-turn charge. Record any actual charges from the account separately.

Start manually only after reviewing the readiness record, from the registered researcher account in elevated Windows PowerShell.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File ./stage_n/Start.ps1 -Stage Start
~~~

## Regression result

All 37 focused offline tests passed in normal Windows PowerShell execution. The initial run inside the managed command sandbox timed out on the inherited Stage J named-pipe integration test. The same mocked named-pipe cases passed both separately and in the complete Windows rerun. The finalized Stage N controller, solver payloads, fault dispositions and snapshot/holdout gates were tested without authenticating either account or executing a GPU workload.
