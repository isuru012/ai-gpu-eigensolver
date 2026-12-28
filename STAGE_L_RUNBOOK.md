# Stage L manual execution

Generate the shared fixtures once, transfer exact bytes, and reuse the frozen plans on resume. No command provisions a Pod.

## Windows preparation and RTX 3060 Ti

~~~powershell
Set-Location C:\Research\ai-gpu-eigensolver
$P='.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
New-Item -ItemType Directory stage-l-work,stage-l-work/models,stage-l-work/plans,stage-l-work/runs
& $P -B -m stage_l.design fixtures stage-l-work/fixtures
& $P -B -m stage_l.design historical stage-l-work/models stage-k-local/cost.json stage-k-cloud3090/stage-k-80calls.tar
& $P -B -m stage_l.package stage-l-source.tar.gz
tar -cf stage-l-inputs.tar -C stage-l-work fixtures models
Get-FileHash stage-l-source.tar.gz,stage-l-inputs.tar
$Cutoff=[DateTimeOffset]::UtcNow.AddMinutes(90).ToUnixTimeSeconds()
foreach($N in 2048,8192) {
  $Plan="stage-l-work/plans/3060ti-cal$N.json"
  $Run="stage-l-work/runs/3060ti-cal$N"
  & $P -B -m stage_l.design plans stage-l-work/fixtures $Plan "cal$N" 3060ti stage-l-work/models
  & $P -B -m stage_l.run run $Plan $Run --deadline $Cutoff
  if ($LASTEXITCODE) { throw 'Calibration stopped' }
  & $P -B -m stage_l.run verify $Plan $Run
  if ($LASTEXITCODE) { throw 'Incomplete calibration' }
  & $P -B -m stage_l.design fit $Run "stage-l-work/models/3060ti-$N.json"
  if ($LASTEXITCODE) { throw 'Calibration did not qualify' }
}
~~~

Exchange both pairs of fit files with the 3090. Compare SHA-256 after transfer. After all four new fits are present:

~~~powershell
$Cutoff=[DateTimeOffset]::UtcNow.AddMinutes(90).ToUnixTimeSeconds()
$Plan='stage-l-work/plans/3060ti-full.json'
$Run='stage-l-work/runs/3060ti-full'
& $P -B -m stage_l.design plans stage-l-work/fixtures $Plan full 3060ti stage-l-work/models
& $P -B -m stage_l.run plan $Plan $Run
& $P -B -m stage_l.run run $Plan $Run --deadline $Cutoff
& $P -B -m stage_l.run verify $Plan $Run
~~~

For the optional cost-only supplement use new plan and run paths and change phase full to cost-only.

## RunPod RTX 3090 or A100

Manually allocate a Pod with one full requested GPU and a network volume mounted at /workspace. Verify the GPU is available in the volume's datacenter. Upload the two archives to /workspace with the Pod's advertised SSH address and port. Keep a copy off-platform. [RunPod network volumes](https://docs.runpod.io/storage/network-volumes)

~~~bash
set -euo pipefail
umask 077
cd /workspace
echo 'REPLACE_SOURCE_SHA  stage-l-source.tar.gz' | sha256sum -c -
echo 'REPLACE_INPUT_SHA  stage-l-inputs.tar' | sha256sum -c -
mkdir -m 700 stage-l
cd stage-l
tar -xzf ../stage-l-source.tar.gz
tar -xf ../stage-l-inputs.tar
python3 -B -m stage_l.package
python3 -m venv .cuda-venv
P=.cuda-venv/bin/python
mkdir -p plans runs logs environment
"$P" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 --report environment/torch.json torch==2.11.0
"$P" -m pip install --only-binary=:all: --report environment/numerical.json numpy==2.2.6 scipy==1.15.3
"$P" -m pip check
"$P" -m pip freeze --all > environment/freeze.txt
nvidia-smi -q > environment/nvidia-smi.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$P" -B -m unittest stage_l.test_stage_l stage_k.test_stage_k
tmux new -s stage-l
~~~

Inside tmux:

~~~bash
set -euo pipefail
cd /workspace/stage-l
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=.cuda-venv/bin/python
GPU=3090
ALLOCATION=$(date -u -d 'REPLACE_WITH_PROVIDER_ALLOCATION_TIME_UTC' +%s)
WINDOW=7200
CUTOFF=$(( ALLOCATION + WINDOW - 1800 ))
run_l() {
  local tag="$GPU-$1"
  "$P" -B -m stage_l.run plan "plans/$tag.json" "runs/$tag"
  /usr/bin/time -p "$P" -B -m stage_l.run run "plans/$tag.json" "runs/$tag" --deadline "$CUTOFF" 2>&1 | tee -a "logs/$tag.log"
  "$P" -B -m stage_l.run verify "plans/$tag.json" "runs/$tag"
}
for n in 2048 8192; do
  "$P" -B -m stage_l.design plans fixtures "plans/$GPU-cal$n.json" "cal$n" "$GPU" models
  run_l "cal$n"
  "$P" -B -m stage_l.design fit "runs/$GPU-cal$n" "models/$GPU-$n.json"
done
sha256sum models/*.json
~~~

For the separate A100 protocol set GPU=a100 and WINDOW=5400 before calculating CUTOFF. Its own two calibration receipts suffice. For the 3090 copy in the verified 3060 Ti receipts. Review the wall-time projection before execution:

~~~bash
"$P" -B -m stage_l.design plans fixtures "plans/$GPU-full.json" full "$GPU" models
"$P" -B -m stage_l.run plan "plans/$GPU-full.json" "runs/$GPU-full"
run_l full
~~~

Detach with Ctrl+B, then D. Use tmux attach to reconnect. Examine results.json for numerical statuses; archive verification can pass for invalid calls. Join any Stage K CSV export to each batch's reservation label to distinguish fits.

## Pause, checkpoint, restore

Pause with touch runs/3090-full/PAUSE. Wait for the worker and runner to exit. Backup locks the campaigns and checks closed batches and fixture manifests. It retains partial reservations. Download the archive and sidecar and verify them before terminating the Pod.

~~~bash
cd /workspace/stage-l
stamp=$(date -u +%Y%m%dT%H%M%SZ)
.cuda-venv/bin/python -B -m stage_l.checkpoint backup . "/workspace/stage-l-$stamp.tar"
(cd /workspace && sha256sum -c "stage-l-$stamp.tar.sha256")
~~~

On the same network volume retain /workspace/stage-l. On a fresh volume install the checksum-verified source there first, then run restore before creating output directories:

~~~bash
cd /workspace/stage-l
python3 -B -m stage_l.package
python3 -B -m stage_l.checkpoint restore . /workspace/REPLACE_CHECKPOINT.tar
~~~

Reuse the same absolute path, GPU class and software pins. Keep original environment receipts and record the replacement host separately. Verify old process cleanup before reconciling a partial using stage_l.run reconcile PLAN RUN --worker-stopped. Keep the partial allocation unscored under the existing rules. Remove the PAUSE marker and resume the exact plan with the remaining budget. Sealed batches are replayed for verification only. Live RunPod and A100 execution are pending first qualification.
