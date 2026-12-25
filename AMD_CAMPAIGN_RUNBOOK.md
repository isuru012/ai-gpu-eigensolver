# AMD follow-on campaign runbook

Use `AMD_CLOUD_RUNBOOK.md` for first qualification. The commands below are for a separate allocation after a passing qualification. Stages H and I may proceed independently. Stage J export and evaluation require the completed and verified NVIDIA final ledger.

These commands are for manual execution after review. No credential or private artifact is needed for package building. Keep the active Windows NVIDIA checkout separate.

## 1. Build and transfer the allowlisted package

From PowerShell on Windows:

```powershell
Set-Location C:\Research\ai-gpu-eigensolver-rocm
$Py = 'C:\Research\ai-gpu-eigensolver\.venv\Scripts\python.exe'
$Bundle = Join-Path $env:TEMP ('lobpcg-amd-' + [guid]::NewGuid().ToString('N') + '.tar.gz')
& $Py -B -m unittest amd_rocm.test_portable -v
& $Py -B -m amd_rocm.package $Bundle
Get-FileHash -Algorithm SHA256 -LiteralPath $Bundle
$Remote = 'lobpcg@YOUR_INSTANCE_HOST'
scp $Bundle "${Remote}:lobpcg-amd.tar.gz"
ssh $Remote
```

Choose a Linux x86-64 image with compatible ROCm 7.2 host driver/runtime, Python 3.12 and one unpartitioned MI300X. Ubuntu 24.04 is the intended environment. Confirm 64 GiB host RAM and 100 GiB free disk before installing. Provide the researcher account GPU access via the provider-supported image and account configuration. Do not use root to execute experiments. [ROCm 7.2 system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.0/reference/system-requirements.html), [PyTorch 2.11.0 ROCm 7.2 wheel index](https://pytorch.org/get-started/previous-versions/).

On Linux, fill in the expected package digest from PowerShell. Set the provider allocation UTC timestamp from the instance console, not the SSH connection time:

```bash
umask 077
cd ~
echo 'PASTE_EXPECTED_SHA256  lobpcg-amd.tar.gz' | sha256sum -c -
mkdir -m 700 lobpcg-amd
tar -xzf lobpcg-amd.tar.gz -C lobpcg-amd
cd lobpcg-amd
df -h .
free -h
export PATH="/opt/rocm/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash amd_rocm/bootstrap.sh
mkdir -p ~/amd-evidence runs fixtures
export ROCR_VISIBLE_DEVICES=0
. .rocm-venv/bin/activate
python -B -m amd_rocm.worker --compatibility | tee ~/amd-evidence/gpu-compatibility.json
ALLOCATED_AT='REPLACE_WITH_PROVIDER_ALLOCATION_TIME_IN_UTC'
date -u -d "$ALLOCATED_AT" +%s > ~/amd-evidence/allocation-epoch
export AMD_ALLOCATION_EPOCH=$(cat ~/amd-evidence/allocation-epoch)
DEADLINE=$(date -u -d "@$(( $(cat ~/amd-evidence/allocation-epoch) + 144000 ))" +%Y-%m-%dT%H:%M:%S+00:00)
```

The compatibility gate requires visible MI300X/gfx942 and HIP 7.2, FP32/FP64 dense and COO sparse products, FP64 symmetric eigensolve/QR, and IEEE settings. Stop if any probe fails. Wheel download origins and hashes are in the two pip reports. Preserve the package, pip reports, Python/Torch revisions, GPU compatibility receipt and ROCm inventory. Record the instance image identifier and provider rate separately.

## 2. Data and exact match choices

Generate on the instance by default:

```bash
python -B -m amd_rocm.fixtures fetch
python -B -m amd_rocm.fixtures matched fixtures/matched
python -B -m amd_rocm.fixtures verify fixtures/matched
```

For byte-identical input comparisons, optionally copy only the original Stage H fixture directory from Windows and verify against the embedded manifest. Use an unused server path:

```powershell
scp -r 'C:\LOBPCG-Pilot\private\phase3-stage-h-inputs-v1' "${Remote}:lobpcg-amd/fixtures/nvidia-source"
```

```bash
python -B -m amd_rocm.fixtures matched fixtures/matched-exact --exact fixtures/nvidia-source
python -B -m amd_rocm.fixtures verify fixtures/matched-exact
```

Choose one fixture directory for all matched stages and keep that same path for resumes. Interrupted fixture preparation preserves its files. Diagnose the failure, then use a new unused directory for a documented preparation attempt.

## 3. Matched Stage H and I

```bash
MATCHED=fixtures/matched
bash amd_rocm/session.sh plan h
bash amd_rocm/session.sh plan i
bash amd_rocm/session.sh run h --root runs/h --fixture "$MATCHED" --deadline "$DEADLINE"
bash amd_rocm/session.sh verify h --root runs/h --fixture "$MATCHED"
python -B -m amd_rocm.report runs/h reports/h
bash amd_rocm/session.sh run i --root runs/i --fixture "$MATCHED" --deadline "$DEADLINE"
bash amd_rocm/session.sh verify i --root runs/i --fixture "$MATCHED"
python -B -m amd_rocm.report runs/i reports/i
```

Inspect qualification and probe outputs before advancing. Batch rows include native stopping and independent CPU diagnostics. If timing or GPU-memory gates fail, retain logs and stop at the relevant stage. Do not interpret compatibility probe timings as benchmark results.

## 4. Export frozen Stage J policies after NVIDIA completion

First run the existing registered Stage J verification command from its own runbook. After that verification succeeds, the following reads its completed ledger without touching the NVIDIA source or reusing any authentication:

```powershell
Set-Location C:\Research\ai-gpu-eigensolver-rocm
$J = 'C:\LOBPCG-Pilot\private\REPLACE_WITH_COMPLETED_STAGE_J_DIRECTORY'
$Out = Join-Path $env:TEMP ('stage-j-frozen-' + [guid]::NewGuid().ToString('N') + '.json')
& $Py -B -m amd_rocm.transfer $J $Out
Get-FileHash -Algorithm SHA256 -LiteralPath $Out
scp $Out "${Remote}:lobpcg-amd/stage-j-frozen.json"
```

The export requires all 24 frozen slots and a final report, checks the slot manifests, and retains both trajectory IDs and all three arms. Verify the received SHA-256 against Windows. The cloud package and export never open the sealed holdout fixtures.

```bash
echo 'PASTE_STAGE_J_EXPORT_SHA256  stage-j-frozen.json' | sha256sum -c -
bash amd_rocm/session.sh plan transfer --bundle stage-j-frozen.json
bash amd_rocm/session.sh run transfer --root runs/transfer --fixture "$MATCHED" --bundle stage-j-frozen.json --deadline "$DEADLINE"
bash amd_rocm/session.sh verify transfer --root runs/transfer --fixture "$MATCHED" --bundle stage-j-frozen.json
python -B -m amd_rocm.report runs/transfer reports/transfer
python -B -m amd_rocm.report runs/i amd-calibration.json --calibrate-from-bundle stage-j-frozen.json
bash amd_rocm/session.sh run recalibrate --root runs/recalibrate --fixture "$MATCHED" --bundle stage-j-frozen.json --calibration amd-calibration.json --deadline "$DEADLINE"
bash amd_rocm/session.sh verify recalibrate --root runs/recalibrate --fixture "$MATCHED" --bundle stage-j-frozen.json --calibration amd-calibration.json
python -B -m amd_rocm.report runs/recalibrate reports/recalibrate
```

## 5. Optional larger workloads

Run this only with remaining wall time and passing memory gates. Workloads execute in increasing size within each layout. A solver returning at the cap without validation is a recorded outcome.

```bash
bash amd_rocm/session.sh plan large
python -B -m amd_rocm.fixtures large fixtures/large
bash amd_rocm/session.sh run large --root runs/large --fixture fixtures/large --deadline "$DEADLINE"
bash amd_rocm/session.sh verify large --root runs/large --fixture fixtures/large
python -B -m amd_rocm.report runs/large reports/large
```

## 6. Pause, resume, recovery and backup

For a batch-boundary pause, use another shell in the project directory:

```bash
touch runs/h/PAUSE
```

The worker progress appears about every 10 seconds. Ctrl+C asks the current worker to stop, with forced cleanup if it fails to exit within its grace period. Always inspect the existing batch and `process.log` before resuming. If a crash leaves a partial reservation, use the same stage arguments with `reconcile`. Reconciliation requires that the worker has exited. It seals surviving complete exports and retains missing calls as `NOT_RUN`. A sealed batch is never repeated. If reservation or payload identity is missing or corrupt, preserve the directory and stop for review.

```bash
bash amd_rocm/session.sh reconcile h --root runs/h --fixture "$MATCHED"
rm -f -- runs/h/PAUSE
export AMD_ALLOCATION_EPOCH=$(cat ~/amd-evidence/allocation-epoch)
DEADLINE=$(date -u -d "@$(( $(cat ~/amd-evidence/allocation-epoch) + 144000 ))" +%Y-%m-%dT%H:%M:%S+00:00)
bash amd_rocm/session.sh run h --root runs/h --fixture "$MATCHED" --deadline "$DEADLINE"
```

Replace h and its arguments with the interrupted stage, reusing the same directories and bundle/calibration paths. Check available billable time before creating any additional instance. A resumed researcher session does not reset the provider clock.

Back up at pause boundaries and prior to deleting the instance. Confirm there are no active workers writing to the directories first. The compact archive excludes large fixture payloads and the virtual environment. The separate fixture archive enables exact offline revalidation when needed.

```bash
cd ~/lobpcg-amd
stamp=$(date -u +%Y%m%dT%H%M%SZ)
members=(runs environment PORTABLE_MANIFEST.json)
for item in reports stage-j-frozen.json amd-calibration.json; do
  if [[ -e "$item" ]]; then members+=("$item"); fi
done
tar -czf "$HOME/amd-evidence/evidence-$stamp.tar.gz" "${members[@]}"
tar -cf "$HOME/amd-evidence/fixtures-$stamp.tar" fixtures
cd ~/amd-evidence
sha256sum "evidence-$stamp.tar.gz" "fixtures-$stamp.tar" gpu-compatibility.json allocation-epoch > "SHA256SUMS-$stamp"
```

```powershell
$Backup = 'D:\VerifiedResearchBackups\MI300X'
New-Item -ItemType Directory -Path $Backup -Force | Out-Null
scp -r "${Remote}:amd-evidence" $Backup
Get-ChildItem "$Backup\amd-evidence" -File | Get-FileHash -Algorithm SHA256
```

Compare the downloaded digests to the manifest. Keep the exact source package separately. Delete/release the billable instance through the provider after confirming the backup. AMD says a powered-off instance can still consume credits. [AMD Developer Cloud FAQ](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
