#!/usr/bin/env bash
set -euo pipefail
umask 077
base=$HOME/amd-managed
project=$base/project
cd "$project"
action=$1 session=$2 source=$3
shift 3
[[ $session =~ ^[0-9a-f]{12}$ && $source =~ ^[0-9a-f]{64}$ ]]
tool=$project/amd_rocm/cloud_remote.sh

if [[ $action == start ]]; then
  seconds=$(( $(date -u -d "$3" +%s) - $(date +%s) ))
  (( seconds > 0 ))
  printf -v command '%q ' timeout --signal=INT --kill-after=25s "${seconds}s" bash "$tool" execute "$session" "$source" "$@"
  tmux new-session -d -s amd-managed "$command"
  exit
fi
if [[ $action == status ]]; then
  tmux list-sessions 2>/dev/null || true
  if [[ -d history/$session ]]; then
    find "history/$session" \( -name '*.log' -o -name '*.exit' \) -type f | sort
    latest=$(find "history/$session" -maxdepth 1 -name '*.log' -type f -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')
    if [[ -n $latest ]]; then tail -n 25 "$latest"; fi
  fi
  exit
fi
if [[ $action == pause ]]; then
  [[ $1 == qualification || $1 == h || $1 == i ]]
  [[ ! -e $base/FROZEN ]]
  test -d "runs/$1"
  touch "runs/$1/PAUSE"
  exit
fi

exec 9>"$base/lifecycle.lock"
flock -n 9 || { echo 'Another lifecycle operation or experiment is active' >&2; exit 1; }
export PATH="/opt/rocm/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ROCR_VISIBLE_DEVICES=0
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES TORCH_ALLOW_TF32_CUBLAS_OVERRIDE

case $action in
  bootstrap)
    attempt=$1
    [[ $attempt =~ ^[0-9a-f]{12}$ && ! -e $base/FROZEN ]]
    mkdir -p "history/$session"
    exec > >(tee -a "history/$session/bootstrap-$attempt.log") 2>&1
    if [[ -e environment && ! -e history/$session/ready.json ]]; then
      mv environment "history/$session/environment-before-$attempt"
      if [[ -e .rocm-venv ]]; then mv .rocm-venv "$base/venv-before-$attempt"; fi
    fi
    export AMD_LOCK_WHEELS=1
    timeout --kill-after=15s "$2" bash amd_rocm/bootstrap.sh
    timeout 2m .rocm-venv/bin/python -B -m amd_rocm.worker --compatibility \
        > "history/$session/compatibility-$attempt.json"
    test -s rocm-wheels.lock
    if [[ ! -f history/$session/ready.json ]]; then
      cp "history/$session/compatibility-$attempt.json" "history/$session/ready.json"
    fi
    ;;
  execute)
    stage=$1 allocated=$2 deadline=$3 attempt=$4
    [[ $stage == qualification || $stage == h || $stage == i ]]
    [[ $attempt =~ ^[0-9a-f]{12}$ && $allocated =~ ^[0-9]+$ && ! -e $base/FROZEN ]]
    test -s "history/$session/ready.json"
    export AMD_ALLOCATION_EPOCH=$allocated
    log="history/$session/$stage-$attempt"
    exec > >(tee "$log.log") 2>&1
    trap 'rc=$?; printf "%s\n" "$rc" > "$log.exit"' EXIT
    python=.rocm-venv/bin/python
    root=runs/$stage
    fixture=fixtures/matched
    if [[ $stage == qualification ]]; then
      fixture=fixtures/qualification
      if [[ ! -f $fixture/manifest.json ]]; then
        if [[ -e $fixture ]]; then mv "$fixture" "history/$session/qualification-fixture-$attempt"; fi
        "$python" -B -m amd_rocm.fixtures qualification "$fixture"
      fi
    else
      test -s history/qualification-pass.json
      "$python" -B - <<'PY'
from pathlib import Path
from amd_rocm.common import digest, read, require

receipt = read(Path("history/qualification-pass.json"))
require(receipt["outcome"] == "PASS" and receipt["valid_calls"] == 13 and
        receipt["recovered_not_run"] == 3 and receipt["tamper_rejected"] is True and
        receipt["terminal_sha256"] == digest(Path("runs/qualification/terminal.json")),
        "Qualification receipt does not match")
PY
      if [[ ! -f $fixture/manifest.json ]]; then
        if [[ -e $fixture ]]; then mv "$fixture" "history/$session/matched-fixture-$attempt"; fi
        "$python" -B -m amd_rocm.fixtures fetch
        "$python" -B -m amd_rocm.fixtures matched "$fixture"
      fi
    fi
    rm -f -- "$root/PAUSE"
    if [[ -f $root/registration.json ]]; then
      bash amd_rocm/session.sh reconcile "$stage" --root "$root" --fixture "$fixture"
    fi
    bash amd_rocm/session.sh run "$stage" --root "$root" --fixture "$fixture" --deadline "$deadline"
    if [[ $stage == qualification && ! -f $root/terminal.json && \
          -f $root/batch-000/exit.json && ! -f $root/batch-000/manifest.json ]]; then
      bash amd_rocm/session.sh reconcile "$stage" --root "$root" --fixture "$fixture"
      bash amd_rocm/session.sh run "$stage" --root "$root" --fixture "$fixture" --deadline "$deadline"
    fi
    if [[ -f $root/terminal.json ]]; then
      if [[ $stage == qualification ]]; then
        "$python" -B -m amd_rocm.qualification "$root" "$fixture" "history/$session/gate-$attempt.json"
        if [[ ! -e history/qualification-pass.json ]]; then
          cp "history/$session/gate-$attempt.json" history/qualification-pass.json
        fi
      else
        bash amd_rocm/session.sh verify "$stage" --root "$root" --fixture "$fixture"
      fi
      "$python" -B -m amd_rocm.report "$root" "reports/$stage-$attempt"
    else
      echo 'No terminal manifest. Inspect the checkpoint before resuming.' >&2
      exit 2
    fi
    ;;
  backup|check)
    backup=$1
    [[ $backup =~ ^[0-9a-f]{12}$ ]]
    archive=$base/backup-$backup.tar.gz
    if [[ $action == backup ]]; then
      printf '%s\n' "$backup" > "$base/FROZEN"
      python3 -B -m amd_rocm.cloud_checkpoint snapshot "$project" "$archive" "$source" --session "$session"
    else
      [[ $(cat "$base/FROZEN") == "$backup" ]]
      python3 -B -m amd_rocm.cloud_checkpoint check-current "$project" "$archive" "$source" --session "$session"
    fi
    sha256sum "$archive" | cut -d' ' -f1
    ;;
  restore)
    [[ ! -e $base/FROZEN ]]
    archive=$base/restore.tar.gz
    printf '%s  %s\n' "$1" "$archive" | sha256sum -c -
    python3 -B -m amd_rocm.cloud_checkpoint restore "$project" "$archive" "$source" --session "$session"
    cd "$project"
    ;;
  retry-qualification)
    [[ ! -e $base/FROZEN && ! -e history/qualification-pass.json ]]
    [[ $1 =~ ^[0-9a-f]{12}$ && -d runs/qualification ]]
    mkdir -p "history/$session"
    mv runs/qualification "history/$session/qualification-failed-$1"
    ;;
  thaw)
    rm -f -- "$base/FROZEN"
    ;;
  *)
    exit 2
    ;;
esac
