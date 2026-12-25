# First AMD Developer Cloud qualification

Use one instance for at most **120 minutes from provider allocation**, including setup and export. Set a local alarm before creation. Finish setup by minute 35, stop qualification work by minute 75, export by minute 105, and aim to delete by minute 115. Release by minute 120 even if a step fails. Powering off can still consume credits. The 480-call campaign is deferred. [AMD Developer Cloud FAQ](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)

## 1. Prepare on Windows before allocating

```powershell
Set-Location C:\Research\ai-gpu-eigensolver-rocm
if ((git branch --show-current) -ne 'experiments/amd-rocm' -or (git status --porcelain)) { throw 'Use the clean, reviewed AMD branch' }
$Py = 'C:\Research\ai-gpu-eigensolver\.venv\Scripts\python.exe'
$Local = Join-Path ([Environment]::GetFolderPath('MyDocuments')) ('lobpcg-amd-' + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $Local | Out-Null
$Bundle = Join-Path $Local 'lobpcg-amd.tar.gz'
& $Py -B -m unittest amd_rocm.test_portable -v
if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed' }
& $Py -B -m amd_rocm.package $Bundle
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
$Digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $Bundle).Hash.ToLowerInvariant()
[IO.File]::WriteAllText("$Bundle.sha256", "$Digest  lobpcg-amd.tar.gz`n")
git rev-parse HEAD
$Digest
$Key = Join-Path $env:USERPROFILE '.ssh\amd-lobpcg-qualification'
New-Item -ItemType Directory -Path (Split-Path $Key) -Force | Out-Null
if (!(Test-Path -LiteralPath $Key)) {
    ssh-keygen -t ed25519 -a 100 -f $Key -C 'amd-lobpcg-qualification'
    if ($LASTEXITCODE -ne 0) { throw 'Key generation failed' }
}
Get-Content -LiteralPath "$Key.pub"
```

Set a passphrase when generating the key. Add only the **public** `.pub` line to the portal. Keep the private key on Windows.

## 2. Select the image and establish SSH

Manually select **1× AMD Instinct MI300X** with full 192 GB HBM (`gfx942`), Ubuntu 24.04 LTS x86-64, at least 64 GiB RAM and 100 GiB free disk. Select the **Vanilla ROCm** Ubuntu 24.04 image with ROCm 7.2.x if offered. The **AMD AI/ML Ready Image** on Ubuntu 24.04 is a fallback if its provider-managed `amdgpu` driver is confirmed compatible with ROCm 7.2.x. Defer allocation if the image requirements cannot be confirmed. Attach the public key, restrict SSH to your IP, and note the image ID, rate, public IP and provider allocation time in UTC. [AMD image options](https://www.amd.com/en/developer/resources/technical-articles/2025/how-to-get-started-on-the-amd-developer-cloud-.html), [AMD AI/ML Ready Image](https://www.amd.com/en/developer/resources/technical-articles/2026/deploying-modelscope-models-on-amd.html), [Driver compatibility](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.4/reference/user-kernel-space-compat-matrix.html)

In the provider console, get the host fingerprint with `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. Compare it with the first SSH prompt.

```powershell
$CloudIP = Read-Host 'AMD instance public IP'
$Remote = "lobpcg@$CloudIP"
$SshOptions = @('-i', $Key, '-o', 'IdentitiesOnly=yes', '-o', 'ForwardAgent=no', '-o', 'HostKeyAlgorithms=ssh-ed25519')
ssh @SshOptions "root@$CloudIP"
```

In the root session:

```bash
set -euo pipefail
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(uname -m) == x86_64 ]]
[[ -c /dev/kfd ]]
timeout 8m apt-get update
timeout 8m apt-get install -y python3.12-venv tmux
id lobpcg >/dev/null 2>&1 || adduser --disabled-password --gecos '' lobpcg
usermod -aG render,video lobpcg
install -d -m 700 -o lobpcg -g lobpcg /home/lobpcg/.ssh
install -m 600 -o lobpcg -g lobpcg /root/.ssh/authorized_keys /home/lobpcg/.ssh/authorized_keys
```

On the AI/ML Ready Image, if `PATH="/opt/rocm/bin:$PATH" command -v rocminfo` fails, install the inventory utility with the following root commands. Keep the provider driver. [AMD Ubuntu repository setup](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.2/install/install-methods/multi-version-install/multi-version-install-ubuntu.html)

```bash
install -d -m 755 /etc/apt/keyrings
curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor --yes -o /etc/apt/keyrings/rocm.gpg
chmod 644 /etc/apt/keyrings/rocm.gpg
printf '%s\n' 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 noble main' > /etc/apt/sources.list.d/lobpcg-rocm.list
timeout 8m apt-get update
version=$(apt-cache madison rocminfo | awk -F ' *[|] *' '$3 ~ /repo.radeon.com\/rocm\/apt\/7.2.4/ {print $2; exit}')
test -n "$version"
timeout 8m apt-get install -y "rocminfo=$version"
```

Run `exit` to return to the same PowerShell session.

## 3. Verify transfer and run the live compatibility gate

```powershell
scp @SshOptions $Bundle "$Bundle.sha256" "${Remote}:"
if ($LASTEXITCODE -ne 0) { throw 'Package upload failed' }
ssh @SshOptions $Remote
```

On Linux, run `tmux new -s amd-qual`. In tmux, replace the digest placeholder with the Windows digest and enter the provider allocation time when prompted.

```bash
set -euo pipefail
umask 077
cd "$HOME"
mkdir -m 700 amd-evidence
read -rp 'Provider allocation UTC (YYYY-MM-DDTHH:MM:SSZ): ' allocated
[[ $allocated =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]]
date -u -d "$allocated" +%s > amd-evidence/allocation-epoch
export AMD_ALLOCATION_EPOCH=$(cat amd-evidence/allocation-epoch)
(( AMD_ALLOCATION_EPOCH <= $(date +%s) ))
printf '%s  lobpcg-amd.tar.gz\n' 'PASTE_WINDOWS_SHA256_HERE' | sha256sum -c -
sha256sum -c lobpcg-amd.tar.gz.sha256
cp lobpcg-amd.tar.gz.sha256 amd-evidence/source-package.sha256
mkdir -m 700 lobpcg-amd
tar --no-same-owner --no-same-permissions -xzf lobpcg-amd.tar.gz -C lobpcg-amd
cd lobpcg-amd
export PATH="/opt/rocm/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ROCR_VISIBLE_DEVICES=0
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
test -r /dev/kfd && test -w /dev/kfd
timeout 60s rocminfo > "$HOME/amd-evidence/rocminfo-preflight.txt"
grep -m1 -w gfx942 "$HOME/amd-evidence/rocminfo-preflight.txt"
df -h .
free -h
setup_seconds=$((AMD_ALLOCATION_EPOCH + 35*60 - $(date +%s)))
(( setup_seconds > 0 ))
timeout --kill-after=15s "${setup_seconds}s" bash amd_rocm/bootstrap.sh 2>&1 | tee "$HOME/amd-evidence/bootstrap.log"
. .rocm-venv/bin/activate
timeout 2m python -B -m amd_rocm.worker --compatibility 2> "$HOME/amd-evidence/gpu-compatibility.stderr" | tee "$HOME/amd-evidence/gpu-compatibility.json"
```

Bootstrap verifies the embedded source manifest and installs Python 3.12 wheels for PyTorch 2.11.0 (ROCm 7.2), NumPy 2.2.6 and SciPy 1.15.3. The compatibility command requires one full MI300X, HIP 7.2, IEEE FP32 settings, live FP32/FP64 dense and COO products, and live FP64 eigensolve and QR. Both commands must succeed. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [ROCm requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.2/reference/system-requirements.html)

## 4. Run and verify qualification

This runs a dense FP64 baseline, a synthetic fixed-step payload on COO, and a dense Stage I diagnostic. A fourth batch exercises Linux reconciliation by stopping after a real GPU warmup. Its three missing calls must stay `NOT_RUN` after resume. The synthetic payload passes NumPy-valued calibration fields through the production renderer and imports the generated solver on the Linux worker. Keep all frozen NVIDIA Stage J policies and ledger data local.

```bash
cd "$HOME/lobpcg-amd"
export AMD_ALLOCATION_EPOCH=$(cat "$HOME/amd-evidence/allocation-epoch")
DEADLINE=$(date -u -d "@$((AMD_ALLOCATION_EPOCH + 75*60))" +%FT%T+00:00)
ROOT=runs/qualification
FIXTURE=fixtures/qualification
python -B -m amd_rocm.fixtures qualification "$FIXTURE"
python -B -m amd_rocm.fixtures verify "$FIXTURE"
bash amd_rocm/session.sh plan qualification | tee "$HOME/amd-evidence/plan.json"
bash amd_rocm/session.sh run qualification --root "$ROOT" --fixture "$FIXTURE" --deadline "$DEADLINE" 2>&1 | tee "$HOME/amd-evidence/run-first.log"
[[ -f "$ROOT/batch-000/call-0.npz" && ! -e "$ROOT/batch-000/manifest.json" ]]
bash amd_rocm/session.sh reconcile qualification --root "$ROOT" --fixture "$FIXTURE" 2>&1 | tee "$HOME/amd-evidence/reconcile.log"
test -f "$ROOT/batch-000/manifest.json"
bash amd_rocm/session.sh run qualification --root "$ROOT" --fixture "$FIXTURE" --deadline "$DEADLINE" 2>&1 | tee "$HOME/amd-evidence/run-resumed.log"
python -B -m amd_rocm.qualification "$ROOT" "$FIXTURE" "$HOME/amd-evidence/qualification-pass.json" 2>&1 | tee "$HOME/amd-evidence/verification.log"
python -B -m amd_rocm.report "$ROOT" reports/qualification
```

Pass requires 13 live returned eigenpairs with native convergence and independent CPU validation against known references. The gate checks residual and eigenvalue error, orthogonality, a finite subspace diagnostic, FP64 NPZ and diagnostic schemas, and all four batch manifests. It also requires rejection of a changed eigenpair archive in a disposable copy.

## 5. Monitor and recover

Open a second SSH session as `lobpcg`, or detach tmux with Ctrl+B then D. Reattach with `tmux attach -t amd-qual`.

```bash
tmux capture-pane -pt amd-qual -S -35
cd "$HOME/lobpcg-amd"
find runs/qualification -type f \( -name process.log -o -name exit.json -o -name results.json \) -print
for log in runs/qualification/batch-*/process.log; do [[ ! -f $log ]] || tail -n 25 "$log"; done
date -u
```

- For a checksum failure, retransmit and verify before extraction.
- For GPU or environment failure, inspect `gpu-compatibility.stderr`, `bootstrap.log`, `id` and `ls -l /dev/kfd /dev/dri/render*`. Reconnect after correcting GPU group membership. Repeat the compatibility gate before starting GPU batches.
- For a partial reservation, inspect its process receipt and confirm the recorded PID has exited before running the same `reconcile` and then `run` commands with the original deadline. An additional lost slot means that attempt cannot pass. If time remains for a corrected retry, set `ROOT=runs/qualification-retry` and repeat from `plan` with fresh output filenames, preserving the prior logs. For a corrupt payload, schema or manifest, preserve the original evidence and stop for review.
- If the wall clock stops the run, export the incomplete evidence and release the instance. Count any retry against the same instance clock.

After reconnecting to a fresh shell, restore the qualification settings with the following commands before reconciliation. Replace the batch path if a later one was interrupted. A live recorded worker must exit before reconciliation.

```bash
cd "$HOME/lobpcg-amd"
. .rocm-venv/bin/activate
export AMD_ALLOCATION_EPOCH=$(cat "$HOME/amd-evidence/allocation-epoch")
DEADLINE=$(date -u -d "@$((AMD_ALLOCATION_EPOCH + 75*60))" +%FT%T+00:00)
ROOT=runs/qualification
FIXTURE=fixtures/qualification
BATCH=$ROOT/batch-000
if [[ -f "$BATCH/process.json" ]]; then
  cat "$BATCH/process.json"
  cat /proc/sys/kernel/random/boot_id
  pid=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pid"])' "$BATCH/process.json")
  ps -p "$pid" -o pid,stat,args || true
fi
```

If the boot ID matches and the recorded qualification worker is still running, request a cooperative stop with `touch "$BATCH/STOP"` and check the PID again. Then run:

```bash
bash amd_rocm/session.sh reconcile qualification --root "$ROOT" --fixture "$FIXTURE"
bash amd_rocm/session.sh run qualification --root "$ROOT" --fixture "$FIXTURE" --deadline "$DEADLINE"
```

## 6. Export and release

After workers exit, in a Linux SSH shell:

```bash
set -euo pipefail
umask 077
cd "$HOME"
members=(amd-evidence)
for item in PORTABLE_MANIFEST.json environment fixtures runs reports; do
  if [[ -e lobpcg-amd/$item ]]; then members+=("lobpcg-amd/$item"); fi
done
tar -czf amd-qualification-evidence.tar.gz "${members[@]}"
sha256sum amd-qualification-evidence.tar.gz > amd-qualification-evidence.tar.gz.sha256
```

In the original PowerShell session:

```powershell
scp @SshOptions "${Remote}:amd-qualification-evidence.tar.gz" "${Remote}:amd-qualification-evidence.tar.gz.sha256" $Local
if ($LASTEXITCODE -ne 0) { throw 'Evidence download failed' }
$Evidence = Join-Path $Local 'amd-qualification-evidence.tar.gz'
$Expected = ((Get-Content -LiteralPath "$Evidence.sha256") -split '\s+')[0]
if ($Expected -notmatch '^[0-9a-f]{64}$' -or (Get-FileHash -Algorithm SHA256 -LiteralPath $Evidence).Hash -ne $Expected) { throw 'Evidence checksum mismatch' }
tar -tzf $Evidence
if ($LASTEXITCODE -ne 0) { throw 'Evidence archive cannot be read' }
```

Delete the Droplet manually in the portal and confirm release before two hours. Save the evidence beside the exact source archive and its checksum. A pass permits Stage H and Stage I independently under a later allocation. Follow `AMD_CAMPAIGN_RUNBOOK.md` from the repository. Stage J transfer and evaluation require NVIDIA campaign completion and final ledger verification.
