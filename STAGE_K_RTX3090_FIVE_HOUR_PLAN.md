# Stage K RTX 3090 first rental

Use one visible full RTX 3090 and the previously verified CUDA package. Pay for no more than five hours from provider allocation. Set the execution cutoff four hours from the billing start and use the last hour for verification, transfer and release. Check the provider's live rate and whether stopped instances still bill before starting. No cloud operation has been run for this readiness update.

## Order and limits

| Priority | Work | Call slots |
| --- | --- | ---: |
| Mandatory | FP64/F17 qualification at 512 and 8192, seeds 10300/10301 | 16 |
| Mandatory | Independent cloud M0/F17 calibration at 8192, seeds 10400/10401 | 8 |
| First evaluation | Matched archived local 8192 input with M0, F17, F25, size, K-local, K-cloud | 24 |
| Next if budget allows | Fresh dense 16384 k=16/b=21, same six methods | 24 |
| Deferred unless qualified and time remains | Fresh dense 32768 at k=32/b=37, or prequalified SuiteSparse workloads and width variations | 24 per fixture |

The first evaluation requires 48 slots including prerequisite calls. Adding the first fresh 16384 comparison brings the total to 72. Before moving to each new size, qualify M0 and F17 there if that size has no prior cloud qualification. Add eight slots to the estimate and retain the qualification separately. Use observed wall seconds per qualification or calibration batch, including CPU validation and startup, to budget. Use at least twice the slowest observed comparable batch as the initial allowance at the same size. At larger sizes start with a single qualification batch and recalculate. Do not approve a whole larger schedule from extrapolation alone. The worker's 600-second ceiling is a timeout, not the expected runtime. If the time remaining cannot cover the next stage and backup, pause before that stage.

Projected memory for dense 16384 is approximately 5.1 GiB at k=16/b=21 and approximately 14.3 GiB for 32768 k=32/b=37. Verify free VRAM and reserve capacity live. Use at least 64 GiB host RAM for 32768 and at least 80 GiB free disk when building and backing up large fixtures. Use [the original workload definitions and sparse qualification requirements](STAGE_K_PROTOCOL.md). Prepare expensive SuiteSparse references outside paid instance time.

## Transfer and qualification

In PowerShell, after you allocate the instance manually:

~~~powershell
$Remote = 'ubuntu@YOUR_HOST'
$Depl = 'artifacts/stage-k-deployment'
Get-FileHash "$Depl/stage-k-cuda-v1.tar.gz"
Get-FileHash stage-k-local/cost.json
scp "$Depl/stage-k-cuda-v1.tar.gz" stage_k_local_analysis/cloud_plan.py stage-k-local/cost.json "${Remote}:"
scp -r stage-k-local/eval8192 "${Remote}:eval8192"
~~~

On the Linux host:

~~~bash
set -euo pipefail
umask 077
cd "$HOME"
echo 'af5b4332bc50e97341f314843d3024f210ece22a90073f21d5a6ccf67819cf4d  stage-k-cuda-v1.tar.gz' | sha256sum -c -
echo 'e9f80fbfce8cf71462a9475df999303cdad0ecfeb134896cb6e8a4e0a8b28c16  cost.json' | sha256sum -c -
mkdir -m 700 stage-k
tar -xzf stage-k-cuda-v1.tar.gz -C stage-k
cd stage-k
bash stage_k/bootstrap.sh
mkdir fixtures plans runs logs
cp "$HOME/cost.json" plans/frozen-local.json
mv "$HOME/eval8192" fixtures/matched8192
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=.cuda-venv/bin/python
BILLING_START=$(date -u -d 'REPLACE_WITH_PROVIDER_ALLOCATION_TIME_UTC' +%s)
echo "$((BILLING_START + 4*3600))" > cutoff.epoch
nvidia-smi
free -h
df -h .
"$P" -B -m stage_k.fixtures fixtures/q512 dense 512 8 13 10300
"$P" -B -m stage_k.fixtures fixtures/q8192 dense 8192 8 13 10300
"$P" -B -m stage_k.fixtures fixtures/cloud-dev8192 dense 8192 8 13 10400
for tag in q512 q8192 cloud-dev8192; do
  "$P" -B -m stage_k.plans plan "plans/$tag.json" "fixtures/$tag" --calibrate
done
~~~

Start a durable shell with `tmux new -s stagek`. Within that shell, use these functions. Disconnect by detaching with Ctrl+B then D. Reattach with `tmux attach -t stagek`.

~~~bash
cd "$HOME/stage-k"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
run_k() {
  /usr/bin/time -p .cuda-venv/bin/python -B -m stage_k.run run "plans/$1.json" "runs/$1" --deadline "$(cat cutoff.epoch)" 2>&1 | tee -a "logs/$1.log"
}
verify_k() {
  .cuda-venv/bin/python -B -m stage_k.run verify "plans/$1.json" "runs/$1"
}
run_k q512 && verify_k q512
~~~

Inspect both batch statuses before moving on. Archive verification alone does not qualify the workload. The fit command deliberately rejects any invalid calibration measurement:

~~~bash
run_k q8192 && verify_k q8192
run_k cloud-dev8192 && verify_k cloud-dev8192
.cuda-venv/bin/python -B -m stage_k.plans fit runs/cloud-dev8192 plans/cloud-cost.json
sha256sum plans/cloud-cost.json plans/frozen-local.json
.cuda-venv/bin/python -B "$HOME/cloud_plan.py" plans/matched8192.json plans/frozen-local.json plans/cloud-cost.json fixtures/matched8192
.cuda-venv/bin/python -B -m stage_k.run plan plans/matched8192.json runs/matched8192
run_k matched8192 && verify_k matched8192
~~~

Use the original archived 8192 local results for the matched platform comparison. The cloud plan labels K-local and K-cloud in each reservation; both use solver method K. When exporting the runner CSV, join the batch ID to its reservation or plan label to distinguish the two. Compare upload–return as well as valid-solution time, since the cloud CPU contributes to validation.

If the budget allows the next matrix, prepare it and test live feasibility:

~~~bash
.cuda-venv/bin/python -B -m stage_k.fixtures fixtures/fresh16384 dense 16384 16 21 20400
.cuda-venv/bin/python -B -m stage_k.plans plan plans/q16384.json fixtures/fresh16384 --calibrate
run_k q16384 && verify_k q16384
.cuda-venv/bin/python -B "$HOME/cloud_plan.py" plans/fresh16384.json plans/frozen-local.json plans/cloud-cost.json fixtures/fresh16384
.cuda-venv/bin/python -B -m stage_k.run plan plans/fresh16384.json runs/fresh16384
~~~

The q16384 timings and exports are a feasibility check on that fixture. **Do not refit** from them. Start `run_k fresh16384 && verify_k fresh16384` only after capacity and wall-time review. The portable `verify` operation checks closed outputs and may pass for terminal numerical failures. Inspect `results.json` or export CSV to check each numerical status.

## Backup and replacement instance

Use `touch runs/matched8192/PAUSE` from a separate shell to stop at a batch boundary. Wait until the worker has exited before archiving. Use a timestamped backup and verify on the recipient before releasing the instance.

~~~bash
cd "$HOME/stage-k"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
.cuda-venv/bin/python -B -m stage_k.plans export runs/matched8192 "logs/matched-$stamp.csv"
tar -cf "$HOME/stage-k-$stamp.tar" plans runs fixtures logs environment cutoff.epoch
(cd "$HOME"; sha256sum "stage-k-$stamp.tar" > "stage-k-$stamp.tar.sha256")
~~~

Restore verified bytes into the **same absolute project path** on a compatible RTX 3090 instance with the same package and software. Keep the original host receipts and record the replacement host. Verify closed batches before resuming; for an incomplete campaign, the resume controller verifies each sealed batch as it walks the ledger. If a reservation is incomplete, verify the recorded worker has exited or the old instance has terminated. Reconcile it explicitly with the same plan/root and `--worker-stopped`. The ambiguous calls stay charged and are never silently repeated. Remove the Pause marker when ready and use `run_k matched8192` again. Set a replacement cutoff only within the remaining authorized rental budget. Preserve any elapsed time and billing evidence from the first allocation.

No live RTX 3090 or replacement-instance test has been performed. The five-hour plan is contingent on qualification, provider availability, and actual wall and transfer times.
