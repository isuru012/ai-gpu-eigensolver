# Stage K manual execution

Use a fresh working directory for all outputs. The commands below start GPU work only when you run the lines marked `run`. The plan has no paid or AI operations.

## Windows RTX 3060 Ti

From the research repo:

~~~powershell
$P = '.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
New-Item -ItemType Directory -Force stage-k-local | Out-Null
& $P -B -m unittest stage_k.test_stage_k
& $P -B -m stage_k.fixtures stage-k-local/q512 dense 512 8 13 10300
& $P -B -m stage_k.plans plan stage-k-local/q.json stage-k-local/q512 --calibrate
& $P -B -m stage_k.run plan stage-k-local/q.json stage-k-local/qualification
$Deadline = [DateTimeOffset]::UtcNow.AddHours(1).ToUnixTimeSeconds()
& $P -B -m stage_k.run run stage-k-local/q.json stage-k-local/qualification --deadline $Deadline
& $P -B -m stage_k.run verify stage-k-local/q.json stage-k-local/qualification
~~~

For actual local development substitute a new 2048 fixture (seed 10400) and fresh plan/root, using the same commands. Fit only after both measured calibration batches qualify:

~~~powershell
& $P -B -m stage_k.plans fit stage-k-local/development stage-k-local/cost.json
& $P -B -m stage_k.fixtures stage-k-local/eval8192 dense 8192 8 13 20400
& $P -B -m stage_k.plans plan stage-k-local/eval.json stage-k-local/eval8192 --cost stage-k-local/cost.json
& $P -B -m stage_k.run plan stage-k-local/eval.json stage-k-local/eval
~~~

Run the displayed evaluation only after reviewing live memory. On either platform use the same `run` command to resume. Sealed batches are verified without rerunning them. If a previous process died before sealing, confirm the worker PID and its descendants have exited or confirm the originating instance is terminated, then run `python -B -m stage_k.run reconcile PLAN ROOT --worker-stopped`. Ambiguous hardware attempts stay charged and unscored. A reservation is never silently relaunched.

## Prepare and upload the CUDA-only source archive

~~~powershell
& $P -B -m stage_k.package stage-k-cuda.tar.gz
Get-FileHash stage-k-cuda.tar.gz -Algorithm SHA256
scp stage-k-cuda.tar.gz ubuntu@YOUR_HOST:stage-k-cuda.tar.gz
~~~

On an Ampere RTX 3090 Linux instance with working NVIDIA driver and Python plus venv support, use the official PyTorch CUDA 12.6 wheel index. No local CUDA toolkit build is required by these wheel-based scripts. Log the provider rate and exact billing start before work. [PyTorch official wheel matrix](https://pytorch.org/get-started/previous-versions/)

~~~bash
set -euo pipefail
echo 'REPLACE_WITH_WINDOWS_SHA256  stage-k-cuda.tar.gz' | sha256sum -c -
mkdir -m 700 ~/stage-k
tar -xzf stage-k-cuda.tar.gz -C ~/stage-k
cd ~/stage-k
bash stage_k/bootstrap.sh
source .cuda-venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
mkdir -p fixtures plans runs backups
BILLING_START=$(date -u -d 'REPLACE_WITH_PROVIDER_START_UTC' +%s)
echo "$(( BILLING_START + 4*3600 ))" > cutoff.epoch
python -B -m stage_k.fixtures fixtures/q512 dense 512 8 13 10300
python -B -m stage_k.plans plan plans/q512.json fixtures/q512 --calibrate
python -B -m stage_k.run plan plans/q512.json runs/q512
tmux new-session -d -s stagek "cd ~/stage-k; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 .cuda-venv/bin/python -B -m stage_k.run run plans/q512.json runs/q512 --deadline $(cat cutoff.epoch) |& tee -a q512.log"
tmux attach -t stagek
~~~

Detach with Ctrl+B then D. For 8192 qualification use a new root/plan and `fixtures/q8192 dense 8192 8 13 10300`. Verify both and project batches from observed wall times. Then use 8192 seed 10400 to produce a hardware calibration distinct from the local one. Run the development fixture with the same plan/run/verify sequence as qualification, then fit with the command below. Example progression after the fit:

~~~bash
python -B -m stage_k.plans fit runs/development plans/cloud-cost.json
python -B -m stage_k.fixtures fixtures/e16384 dense 16384 16 21 20400
python -B -m stage_k.plans plan plans/e16384.json fixtures/e16384 --cost plans/cloud-cost.json
python -B -m stage_k.run plan plans/e16384.json runs/e16384
~~~

For 32768 use new paths and the same recipe after memory qualification, earliest-stop forecasting and verification of 16384. For sparse use the official [BMW7st_1 and audikw_1 Matrix Market links](https://sparse.tamu.edu/GHS_psdef), record the origin and SHA-256 in the registration, and pass the reviewed digest:

~~~bash
python -B -m stage_k.fixtures fixtures/bmw8 bmw7st_1 141347 8 13 20400 --archive sources/bmw7st_1.tar.gz --pin REVIEWED_SHA256
python -B -m stage_k.fixtures fixtures/audikw8 audikw_1 943695 8 13 20400 --archive sources/audikw_1.tar.gz --pin REVIEWED_SHA256
~~~

Do not use failed or unresolved sparse references. Sparse CPU references can dominate the rental; prepare outside paid instance time where practical. Independent CPU operations can need substantial host RAM.

For Stage J compare only byte-verified matched cases. Use the verified researcher-private Stage J transfer archive. Extract only the requested original Stage H operator/reference subtree, desired Stage J starts and `stage-j-frozen.json`. Make a new copy per trajectory with basename equal to the original case, replace its `x.npy` with that trajectory’s archived start, and generate the plan with `--bundle stage-j-frozen.json`. The campaign records the hashes of these copies in every batch. The Stage J holdout subtree is unnecessary here. Do not upload any agent data.

## Checkpoint, backup, resume

Pause between batches with `touch runs/e16384/PAUSE`. After the runner exits, export a unique incremental CSV and archive the source package, environment, plan, cutoff, fixture manifests or exact fixture bytes, and run directory. Do not back up a directory while a batch writes to it.

~~~bash
python -B -m stage_k.plans export runs/e16384 backups/e16384-$(date -u +%Y%m%dT%H%M%SZ).csv
tar -cf ~/stage-k-checkpoint.tar runs plans fixtures cutoff.epoch environment backups
(cd ~; sha256sum stage-k-checkpoint.tar > stage-k-checkpoint.tar.sha256)
~~~

From the researcher machine copy both with SCP and verify the digest locally before releasing the instance. On a replacement instance install from the same source package, verify before extracting, and restore beneath the same absolute project path. Verify closed batches and preserve the old environment receipts. Do not mix distinct GPU models or versions into a single comparison. Remove only the Pause marker after review and reuse the exact plan and run directory. Use a new cutoff within the authorized budget if the provider gives a replacement allocation. When complete:

~~~bash
python -B -m stage_k.run verify plans/e16384.json runs/e16384
~~~

A fully closed campaign has one manifest per planned batch. Incomplete runs retain their reservations, process diagnostics and any exports. Under verified process cleanup an interrupted record can be reconciled without repeating it. Linux/CUDA and replacement-instance procedures still need qualification on hardware.
