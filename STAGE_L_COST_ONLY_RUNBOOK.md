# Stage L registered cost-only ablation

## Frozen design and interpretation

Run 24 batches per GPU, 96 calls per GPU and 192 total. Each of the six original evaluation fixtures receives each of four registered cost vectors (fit GPU × fit dimension), one warmup and three measured calls. The schedule uses the original rotation and reversal. There are no new calibration runs, controls, fixture seeds or policy changes.

All configurations use the 3090/2048 work prior: baseline 40, F17 finishing prior 31 and contraction rho 0.6147580148959619. Exactly five values come from the four immutable donors: FP64 step cost, mixed step cost, cast, repair and monitoring proxy. The preflight checks donor receipt hashes, plan order, fixture hashes, identical prior values and the five exact donor values. These are fitted timing coefficients and proxies; the intervention does not separately identify a kernel-level causal mechanism. Keep all numerical tolerances, precision paths and failure rules unchanged.

Primary contrasts are within each execution GPU and current session. At fixed donor dimension compare 3090 versus 3060 Ti donor cost vectors; at fixed donor GPU compare cost vectors from 8192 versus 2048. Pair by exact fixture. Report medians of three measured clocks separately for synchronized solver, upload-through-return and time to a valid solution. Preserve incomplete and invalid calls. Compute log ratios only for complete valid cells. Report each fixture, grouped dense and grid geometric means, and within-cell timing ranges. Forecast errors are predicted minus observed FP64 finishing steps at the actual switch only. Log earlier forecasts as unobserved alternatives. Track entry selection, memory eligibility, total iterations, switch step/trigger, the five costs and FP64 finishing separately.

- **Positive effect.** Holding the convergence prior fixed, different cost vectors change entry or the switch, with a corresponding valid-time advantage that persists across the comparable fixtures in that workload group and is large relative to within-cell timing ranges. If a route changes and performance worsens, report an adverse cost effect.
- **Negative result.** The cost vectors do not change precision decisions on the tested inputs, or no repeatable performance benefit accompanies the changed routing. Report exact routes and times; this does not establish equivalence outside the tested inputs.
- **Inconclusive.** Valid coverage differs, timing ranges overlap materially, or fixture effects disagree. Report tradeoffs with their per-fixture signs rather than pooling them into a claim. Repeated timings are technical replicates, not independent fixtures.

The previous complete-fit Stage L, F17/F25 and M0 data are historical context only. The registered cost-only schedule has no fresh control batches. Keep device/session records separate, including driver, runtime version, timing window and host CPU. Do not interpret differences from the previous rental as policy effects. A different host can alter validation and upload-return independently of solver time. Analyze within-session paired costs first and treat timing-only differences between identical routes as possible session noise.

## Local RTX 3060 Ti

Run the exact launcher below from the existing research machine. It never calls calibration or the primary evaluation:

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File C:\Research\ai-gpu-eigensolver\stage_l_ablation\Resume-Local.ps1 -Stage Run
~~~

Use Plan for a CPU-only memory and identity check, and Verify after completion. Set a PAUSE marker in stage-l-work/runs/3060ti-cost-only from another console to stop between batches. Run again with the same command and plan; it verifies sealed batches and archives the marker. If an interrupted batch has no manifest, preserve the receipts, confirm the worker and its descendants have exited, then use the existing reconcile action with the same plan and run root before resuming. Do not create a replacement batch for committed call slots.

~~~powershell
& .\.venv\Scripts\python.exe -B -m stage_l_ablation.report stage-l-work stage-l-work/plans/3060ti-cost-only.json stage-l-work/runs/3060ti-cost-only 3060ti stage-l-work/3060ti-cost-only-summary
~~~



## RTX 3090 single rental

Run **96 cost-only slots (24 batches)**, then **32 independent sparse diagnostic slots (8 batches)** under the [registered diagnostic protocol](STAGE_L_SPARSE_DIAGNOSTIC_PROTOCOL.md). The verified 311 MB bundle and its checksum are unchanged. The two new operational files below accompany that bundle. Use the external runbook and new local launcher. The copies of the earlier runbook and launcher embedded in the immutable archive are historical.

### Upload and install

From the Windows research repository, use the Pod's direct TCP SSH endpoint. Upload to `/root`. In the previous session the observed speeds were 2.7 MB/s to `/root` and 128.5 KB/s to `/workspace`, roughly two versus 40 minutes for this bundle before overhead. Confirm that the persistent volume is attached before running. Ignore any older incomplete package on it.

~~~powershell
$Key = Join-Path $env:USERPROFILE '.ssh\runpod-research'
$Port = 'REPLACE_WITH_POD_SSH_PORT'
$Pod = 'root@REPLACE_WITH_POD_SSH_HOST'
$Bundle = 'artifacts/stage-l-ablation-deployment/stage-l-cloud-session-v1.tar.gz'
$Pin = 'cadcec6aea650349a96fb805dd3d7db9c35baf36eec3562349efbbeaaffc0780'
if ((Get-FileHash $Bundle -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Pin) { throw 'Local bundle SHA-256 mismatch' }
ssh -i $Key -p $Port $Pod 'umask 077; mkdir -p /root/stage-l-incoming'
if ($LASTEXITCODE) { throw 'SSH setup failed' }
scp -i $Key -P $Port $Bundle "$Bundle.sha256" stage_l_ablation/Run-CloudLocal.sh stage_l_ablation/cloud_checkpoint.py "${Pod}:/root/stage-l-incoming/"
if ($LASTEXITCODE) { throw 'Upload failed' }
ssh -i $Key -p $Port $Pod
~~~

The previous successful RTX 3090 pip receipt specifies Linux x86-64 **CPython 3.12.3**. Use that interpreter and venv support in the image. The earlier Python 3.10 instruction was incorrect for this matched comparison. Keep PyTorch 2.11.0+cu126, NumPy 2.2.6 and SciPy 1.15.3. No intentional numerical environment difference is planned. Record image, host, driver and package differences between rentals. The installation resolves transitive dependencies, so capture its freeze and compare it with the historical freeze when interpreting timing.

~~~bash
set -euo pipefail
umask 077
mountpoint -q /workspace
df -h /root /workspace
nvidia-smi
cd /root/stage-l-incoming
echo 'cadcec6aea650349a96fb805dd3d7db9c35baf36eec3562349efbbeaaffc0780  stage-l-cloud-session-v1.tar.gz' | sha256sum -c -
python3.12 -c 'import sys; assert sys.version_info[:3] == (3,12,3), sys.version'
if [[ ! -e /root/stage-l ]]; then
  S=$(mktemp -d /root/stage-l-restore.XXXXXXXX)
  tar -xzf stage-l-cloud-session-v1.tar.gz -C "$S"
  mv -T --no-clobber "$S" /root/stage-l
fi
cd /root/stage-l
for f in Run-CloudLocal.sh cloud_checkpoint.py; do
  s="/root/stage-l-incoming/$f"
  d="stage_l_ablation/$f"
  if [[ -e "$d" ]]; then cmp "$s" "$d"; else install -m 600 "$s" "$d"; fi
done
sha256sum stage_l_ablation/Run-CloudLocal.sh stage_l_ablation/cloud_checkpoint.py
if [[ ! -x .cuda-venv/bin/python ]]; then python3.12 -m venv .cuda-venv; fi
P=.cuda-venv/bin/python
R=$(mktemp -d /root/stage-l-install.XXXXXXXX)
"$P" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 --report "$R/torch.json" torch==2.11.0
"$P" -m pip install --only-binary=:all: --report "$R/numerical.json" numpy==2.2.6 scipy==1.15.3
"$P" -m pip check
"$P" -m pip freeze --all > "$R/freeze.txt"
nvidia-smi -q > "$R/nvidia-smi.txt"
"$P" -B -c 'import sys,numpy as n,scipy as s,torch as t; assert sys.version_info[:3]==(3,12,3); assert (n.__version__,s.__version__,t.__version__,t.version.cuda,t.version.git_version)==("2.2.6","1.15.3","2.11.0+cu126","12.6","70d99e998b4955e0049d13a98d77ae1b14db1f45")'
bash stage_l_ablation/Run-CloudLocal.sh plan cost
bash stage_l_ablation/Run-CloudLocal.sh plan sparse
printf 'Installation receipts: %s\n' "$R"
~~~

Retain the printed installation receipt path for the execution step. Both plans must pass. If an earlier deployment created a symlink or mount at `runs`, stop and preserve it. This launcher requires local `runs`, `logs`, and `environment` on the active container filesystem. Never point them at the global volume. All experiment locking, receipt publication and active ledgers happen locally.

### Execute, checkpoint, and download

Use tmux to survive SSH disconnection. Work from the original absolute execution path `/root/stage-l`. The **90-minute total** includes installation, execution and export. Use a 75-minute work cutoff measured from the billed start and keep 15 minutes for export and release. Budget up to 50 minutes for setup and 15–25 minutes for both blocks and verification. Check actual progress after the first block. The runner requires its batch timeout plus 90 seconds to fit before cutoff. Allow at least 15 GiB free on active and persistent storage. Rental compute charge is capped by 1.5 times the quoted hourly rate if released on time, excluding storage and transfers.

~~~bash
tmux new -s stage-l
~~~

~~~bash
cd /root/stage-l
set -euo pipefail
umask 077
D=/workspace/stage-l-cloud-session-v1
mountpoint -q /workspace
mkdir -p "$D/checkpoints" runs logs environment
R=/root/REPLACE_WITH_PRINTED_INSTALL_RECEIPT_DIRECTORY
cp -a --no-clobber "$R" environment/
sha256sum stage_l_ablation/Run-CloudLocal.sh stage_l_ablation/cloud_checkpoint.py > "environment/operational-files-$(date -u +%Y%m%dT%H%M%SZ).sha256"
START=$(date -u -d 'REPLACE_WITH_BILLED_START_UTC' +%s)
CUTOFF=$((START + 75*60))
checkpoint() {
  local tag="$1" local_dir remote_dir
  local_dir=$(mktemp -d /root/stage-l-checkpoint.XXXXXXXX)
  bash stage_l_ablation/Run-CloudLocal.sh checkpoint "$local_dir/checkpoint.tar"
  (cd "$local_dir"; sha256sum checkpoint.tar > checkpoint.tar.sha256)
  remote_dir=$(mktemp -d "$D/checkpoints/$tag.XXXXXXXX")
  cp "$local_dir/checkpoint.tar" "$local_dir/checkpoint.tar.sha256" "$remote_dir/"
  (cd "$remote_dir"; sha256sum -c checkpoint.tar.sha256)
  printf 'Verified checkpoint: %s; fast download copy: %s\n' "$remote_dir" "$local_dir"
}
bash stage_l_ablation/Run-CloudLocal.sh run cost "$CUTOFF" 2>&1 | tee -a logs/cost.log
bash stage_l_ablation/Run-CloudLocal.sh verify cost
checkpoint cost
bash stage_l_ablation/Run-CloudLocal.sh run sparse "$CUTOFF" 2>&1 | tee -a logs/sparse.log
bash stage_l_ablation/Run-CloudLocal.sh verify sparse
checkpoint complete
~~~

The complete checkpoint includes both runs. Download the verified local copy for speed, or use the corresponding persistent copy after container loss. Run from the same Windows PowerShell where the connection variables were set.

~~~powershell
$RemoteDir = 'REPLACE_WITH_PRINTED_CHECKPOINT_DIRECTORY'
$Dest = 'E:\Research\LOBPCG-archive-v1\stage-l-cloud-session-v1'
New-Item -ItemType Directory -Force $Dest | Out-Null
scp -i $Key -P $Port -r "${Pod}:$RemoteDir" $Dest
if ($LASTEXITCODE) { throw 'Checkpoint download failed' }
$Dir = Join-Path $Dest (($RemoteDir -split '/')[-1])
$Tar = Join-Path $Dir 'checkpoint.tar'
$Want = (Get-Content "$Tar.sha256").Split(' ')[0].ToLowerInvariant()
if ((Get-FileHash $Tar -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Want) { throw 'Checkpoint SHA-256 mismatch' }
~~~

### Pause, resume, or restore after container loss

For a deliberate pause, create `runs/3090-cost-only/PAUSE` or `runs/3090-fresh-sparse/PAUSE` under `/root/stage-l` from a second shell. Wait until the launcher exits and the current batch closes. Run the following from a researcher SSH shell once execution has stopped.
~~~bash
cd /root/stage-l
set -euo pipefail
umask 077
mountpoint -q /workspace
D=/workspace/stage-l-cloud-session-v1
mkdir -p "$D/checkpoints"
T=$(mktemp -d /root/stage-l-checkpoint.XXXXXXXX)
bash stage_l_ablation/Run-CloudLocal.sh checkpoint "$T/checkpoint.tar"
(cd "$T"; sha256sum checkpoint.tar > checkpoint.tar.sha256)
S=$(mktemp -d "$D/checkpoints/paused.XXXXXXXX")
cp "$T/checkpoint.tar" "$T/checkpoint.tar.sha256" "$S/"
(cd "$S"; sha256sum -c checkpoint.tar.sha256)
printf 'Verified checkpoint: %s; fast download copy: %s\n' "$S" "$T"
~~~
The wrapper locks locally and the snapshot preserves sealed and interrupted batches. No live worker may remain during a checkpoint. If the shell or worker died unexpectedly, inspect its process receipt and confirm the worker and descendants are gone before taking the snapshot. A container loss before a verified copy can lose progress after the most recent checkpoint.

For a replacement container, repeat the upload and installation steps. Do **not** create the three local state directories before restore. Copy back a verified archive and validate its hash locally. This restores exact files and verifies reservations against the same absolute fixture paths.

~~~bash
cd /root/stage-l
set -euo pipefail
D=/workspace/stage-l-cloud-session-v1
Saved="$D/checkpoints/REPLACE_WITH_VERIFIED_CHECKPOINT_DIRECTORY"
mountpoint -q /workspace
T=$(mktemp -d /root/stage-l-recovery.XXXXXXXX)
cp "$Saved/checkpoint.tar" "$Saved/checkpoint.tar.sha256" "$T/"
(cd "$T"; sha256sum -c checkpoint.tar.sha256)
read -r PIN _ < "$T/checkpoint.tar.sha256"
bash stage_l_ablation/Run-CloudLocal.sh restore "$T/checkpoint.tar" "$PIN"
~~~

To resume in either case, set the original cutoff for the current rental, retain the newly recorded environment receipt if this is a replacement Pod, and choose the existing block. Copy the new installation receipt directory into local `environment/` after restoration. If a batch is open, confirm no worker or descendant is running, then use the explicit reconcile command. It preserves unscored interrupted slots under the registered policy. Never recreate an existing reservation.

~~~bash
cd /root/stage-l
KIND=cost                         # use sparse after cost is sealed
RUN=runs/3090-cost-only            # use runs/3090-fresh-sparse for sparse
START=$(date -u -d 'REPLACE_WITH_CURRENT_RENTAL_BILLED_START_UTC' +%s)
CUTOFF=$((START + 75*60))
# For an interrupted batch only, after confirming the worker tree has exited:
# bash stage_l_ablation/Run-CloudLocal.sh reconcile "$KIND" --worker-stopped
if [[ -f "$RUN/PAUSE" ]]; then mv "$RUN/PAUSE" "$(mktemp "logs/$KIND-pause.XXXXXXXX")"; fi
set -o pipefail
bash stage_l_ablation/Run-CloudLocal.sh run "$KIND" "$CUTOFF" 2>&1 | tee -a "logs/$KIND.log"
bash stage_l_ablation/Run-CloudLocal.sh verify "$KIND"
~~~

Export again at completion. The original transfer archive, historical results and numerical gates remain unchanged. Neither block tunes on the Stage L evaluation fixtures.
