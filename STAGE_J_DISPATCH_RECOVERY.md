# Stage J fixed-policy dispatch recovery

The private v2 campaign completed six M0 reference batches, with four calls per batch. Trajectory 1, round 1 reserved the deterministic F17 policy and staged its first evaluation, Fashion-MNIST 8192, requesting eight largest eigenpairs at block width 13. The archive contains no candidate worker row, calibration or eigenpair export. Both agent authentication canaries passed, and the protected CPU session gate passed.

The protected worker reached spec.loader.exec_module while importing generated solver.py and raised NameError because np was undefined. The generated assignment of _policy_calibration embedded np.float64(0.307935868252078) via repr. Stage J had serialized a NumPy scalar retained by the in-memory calibration fit. The template imported no NumPy alias. This was a trusted dispatch defect before solver entry. The fixed F17 configuration was valid and remains unchanged. Neither the Stage H and I worker payloads nor the six v2 M0 references injected that calibration assignment. The v2 exit receipt recorded WORKER_ERROR after about 1.964 seconds of worker execution and 48.516 seconds of protected transport. The original transport did not archive the numerical process exit code.

The generated policy payload now normalizes all calibration fields to finite, validated Python float literals before either renderer sees them. The protected broker retains the actual worker process exit code when observed and extracts a sanitized traceback fingerprint for researcher diagnostics. It preserves full worker stdout and stderr in the private attempt. This change adds no candidate-edit authority and makes no mathematical or scheduling amendment.

The v3 registration links the v2 pin and the exact failed partial manifest. It requires the expected failed F17 import trace, frozen task identity, absence of candidate rows and exports, the original first proposal and reservation hashes, and the six sealed reference manifests. The new broker replays the six v2 references under the original registration without launching workers. It copies the original first proposal and reservation verbatim into the continuation and stages only the unexecuted candidate evaluations. The first deterministic configuration uses its existing slot. This recorded retry replaces no result. The failed v2 attempt remains intact in its original directory. The two authenticated receipts, protected CPU canary and prior input fixtures are reused. The existing holdout commitment, independent numerical gates, protected runtime and 420-call ceiling are unchanged. Exactly 24 GPU calls count against that ceiling and **up to 396 remain**.

The protected worker itself and its validator are unchanged. Use the original account credentials once per researcher session. Passwords and authentication contents are not logged.

## Manual resume

Open elevated Windows PowerShell as the registered researcher. Resume starts the v3 continuation with independent replay of all existing references. The first fresh GPU batch is the original F17 Fashion-MNIST 8192 workload. The previous pipe recovery and authentication artifacts are retained. No GPU launch is required for the audit command.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File C:\Research\ai-gpu-eigensolver\stage_j_execution\Start.ps1 -Stage Resume
.\.venv\Scripts\python.exe -B -m stage_j_execution.live audit-recovery
~~~

Use Pause from a second elevated shell and Verify for the completed archive. Further unsealed evidence stops automatic retry and requires reconciliation.
