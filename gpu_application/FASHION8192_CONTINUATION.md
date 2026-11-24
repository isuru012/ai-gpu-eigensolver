# Fashion-MNIST 8192 continuation after archive checksum correction

The archived Fashion 8192 attempts failed before fixture generation. The configured test-image MD5 was 5c965bf0a639b31b8f53240b1b52f4d7. The official test archive uses bef4ecab320f06d8554ea6380940ec79, which matches the local file. The training archive also matches the published value. The loader still checks the compressed archive MD5 and records SHA-256 in fixture provenance. Both local files passed the corrected loader and IDX header/payload checks in 64-image CPU fixture builds. See [Zalando's official download table](https://github.com/zalandoresearch/fashion-mnist#get-the-data).

The historical ledgers retain 104 valid GPU solves per campaign, two checksum errors total, and one earlier missing-file skip. The frozen winner is dense-width125 for the 175120 campaign and dense-reference-padded for the 181824 campaign. Neither was selected using held-out data.

Changing fixtures.py changes the source identity. Do not resume either historical directory with the corrected source. Start a new Fashion 8192 continuation for each campaign you intend to report. The continuation checks the original held-out manifest and failed ledger, requires the same configuration and independent gates, verifies the frozen selection against the Fashion 4096 manifest, and records original source hashes and the correction in the new run.json. The new run uses normal source identity and resume checks. No development runs are dispatched.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$Campaigns = @(
    'artifacts/gpu-application-dense/20261124-175120-c89692f5bfe749659220531f2b711115',
    'artifacts/gpu-application-dense/20261124-181824-bb620f623c774920adbe69f9fac41855'
)
foreach ($Campaign in $Campaigns) {
    $Out = 'artifacts/gpu-application-dense-continuations/' + (Split-Path -Leaf $Campaign)
    & $Python -m gpu_application.run --dense --mode heldout --case fashion8192 --continue-from $Campaign --plan
    if ($LASTEXITCODE) { throw "Continuation preview failed for $Campaign" }
    & $Python -m gpu_application.run --dense --mode heldout --case fashion8192 --continue-from $Campaign $Out
    if ($LASTEXITCODE) { throw "Continuation failed for $Campaign" }
    & $Python -m gpu_application.run --dense --mode verify --case fashion8192 $Out
    if ($LASTEXITCODE) { throw "Verification failed for $Out" }
    Get-Content -LiteralPath (Join-Path $Out 'attempts.jsonl')
}
```

A verified ledger can contain preparation or qualification failures. Check it for the expected 12 held-out measurement rows per campaign. If interrupted, clear any STOP sentinel and rerun the held-out command for that same Campaign and Out with --resume. Keep the corrected source and inputs fixed until completion. Back up the new results alongside the original campaigns.
