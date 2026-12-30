#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /root/stage-l
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.cuda-venv/bin/python
action="${1:?use plan, run, verify, or reconcile}"
kind="${2:?use cost or sparse}"
case "$kind" in
  /*) [[ "$action" == checkpoint || "$action" == restore ]] ;;
  cost) plan=plans/3090-cost-only.json; run=runs/3090-cost-only ;;
  sparse) plan=stage-l-work/convergence-diagnostic/3090.json; run=runs/3090-fresh-sparse ;;
  *) echo "Unknown experiment: $kind" >&2; exit 2 ;;
esac
[[ "$(findmnt -n -o FSTYPE -T "$PWD")" != fuse* ]]
for dir in runs logs environment; do
  [[ ! -L "$dir" ]]
  if [[ -d "$dir" ]]; then
    [[ "$(findmnt -n -o TARGET -T "$dir")" == "$(findmnt -n -o TARGET -T "$PWD")" ]]
  fi
done
exec 9>.cloud-session.lock
flock -n 9
if [[ "$action" == checkpoint || "$action" == restore ]]; then
  "$P" -B -m stage_l_ablation.cloud_session verify
  shift
  if [[ "$action" == checkpoint ]]; then
    "$P" -B -m stage_l_ablation.cloud_checkpoint backup "$@"
  else
    "$P" -B -m stage_l_ablation.cloud_checkpoint restore "$@"
  fi
  exit
fi
"$P" -B -m stage_l_ablation.cloud_session verify
case "$action" in
  plan|verify) "$P" -B -m stage_l.run "$action" "$plan" "$run" ;;
  run)
    cutoff="${3:?supply fixed UTC cutoff epoch from the original rental start}"
    [[ "$cutoff" =~ ^[0-9]+$ ]]
    if [[ "$kind" == sparse ]]; then
      "$P" -B -m stage_l.run verify plans/3090-cost-only.json runs/3090-cost-only
    fi
    if [[ -e "$run/PAUSE" ]]; then
      echo "PAUSE marker still present. Archive it before manual resume." >&2
      exit 2
    fi
    nvidia-smi --query-gpu=name,driver_version,memory.free,memory.total --format=csv
    "$P" -B -u -m stage_l.run run "$plan" "$run" --deadline "$cutoff"
    if [[ -e "$run/PAUSE" ]]; then exit 0; fi
    "$P" -B -m stage_l.run verify "$plan" "$run"
    ;;
  reconcile)
    [[ "${3:-}" == --worker-stopped ]]
    "$P" -B -m stage_l.run reconcile "$plan" "$run" --worker-stopped
    ;;
  *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
