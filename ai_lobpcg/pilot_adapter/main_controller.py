"""Resumable main campaign stages. All durable state is researcher-private."""
import argparse
import json
from pathlib import Path
import shutil

from ai_lobpcg.broker import VENDOR, atomic, digest, manifest, read_json, verify_manifest
from ai_lobpcg.inputs import LIMITS_PATH
from ai_lobpcg.pilot_adapter.main_registration import (
    freeze_nominations, reserve_proposal, schedule, verify_round,
)


def next_stage(root):
    for row in schedule():
        pair, slot = row["pair"], row["slot"]
        folder = root / pair
        release = folder / f"release-{slot:03d}.json"
        if release.exists():
            if read_json(release) != verify_round(root, pair, slot):
                raise ValueError("Released feedback changed")
            continue
        if slot > 1:
            previous = folder / f"release-{slot - 1:03d}.json"
            if read_json(previous) != verify_round(root, pair, slot - 1):
                raise ValueError("Previous feedback changed")
        for arm in row["order"]:
            run = folder / arm
            intent = run / f"intent-{slot:03d}.json"
            if not intent.exists():
                return dict(action="generate", **row, arm=arm)
        for arm in row["order"]:
            proposal = folder / arm / f"proposal-{slot:03d}"
            if not (proposal / "manifest.json").exists() or not (proposal / "feedback.json").exists():
                return dict(action="submit", **row, arm=arm)
            verify_manifest(proposal)
        atomic(release, verify_round(root, pair, slot))
    keys = [f"pair-{pair:02d}/{arm}" for pair in range(1, 4) for arm in ("A", "B")]
    for key in keys:
        if not (root / key / "nomination.json").exists():
            return dict(action="nominate", key=key)
    frozen = root / "frozen-nominations.json"
    if not frozen.exists():
        freeze_nominations(root)
    if read_json(frozen) != {key: digest(root / key / "nomination.json") for key in keys}:
        raise ValueError("Frozen nominations changed")
    for key in ["baseline", *keys]:
        output = root / "final" / key.replace("/", "-")
        if not output.exists():
            source = VENDOR / "solver.py" if key == "baseline" else Path(read_json(root / key / "nomination.json")["solver"])
            if key != "baseline" and digest(source) != read_json(root / key / "nomination.json")["sha256"]:
                raise ValueError("Nominee changed")
            return dict(action="final", key=key, output=str(output), source=str(source))
        verify_manifest(output)
    return {"action": "complete"}


def registration(root, baseline, holdout, pin):
    cert = read_json(baseline / "baseline.json")
    verify_manifest(baseline)
    record = read_json(root / "registration.json")
    if (not cert["passed"] or cert["protocol"] != record["protocol"] or record["schedule"] != schedule()
            or cert["identity"]["protected_runtime_sha256"] != pin
            or digest(holdout / "seal.json") != record["holdout_sha256"]
            or cert["limits"] != read_json(LIMITS_PATH)["independent_validation"]):
        raise ValueError("Campaign registration mismatch")
    return record


def consume_without_gpu(root, pair, slot, arm, intake, baseline, reason):
    """Preserve partial work and record NOT_RUN without replaying a reserved call."""
    run = root / pair / arm
    if not (run / f"intent-{slot:03d}.json").is_file():
        raise ValueError("Cannot close an unreserved slot")
    registered = read_json(root / "registration.json")
    proposal = run / f"proposal-{slot:03d}"
    if (proposal / "manifest.json").exists():
        verify_manifest(proposal)
        if (proposal / "feedback.json").exists():
            raise ValueError("Completed proposal is immutable")
        archived = run / f"interrupted-{slot:03d}"
        if archived.exists():
            raise FileExistsError(archived)
        proposal.rename(archived)
    elif proposal.exists():
        archived = run / f"interrupted-{slot:03d}"
        if archived.exists():
            raise FileExistsError(archived)
        proposal.rename(archived)
    else:
        archived = None
    proposal.mkdir()
    if intake.is_dir():
        shutil.copytree(intake, proposal / "intake")
    interrupted = archived or (run / f"evaluation-intent-{slot:03d}").exists()
    private_reason = "WORKER_INTERRUPTED" if interrupted else reason
    charge = 0
    if interrupted:
        consumed = sum(read_json(p)["elapsed_seconds"] for p in run.glob("proposal-*/summary.json"))
        # Preserve the charge when an existing terminal receipt is available.
        previous_summary = archived / "summary.json" if archived else None
        charge = (read_json(previous_summary)["elapsed_seconds"] if previous_summary and previous_summary.exists() else
                  min(registered["protocol"]["proposal_seconds"],
                      max(0, registered["protocol"]["gpu_seconds"] - consumed)))
    jobs = read_json(baseline / "local/jobs.json")
    observed = {}
    if archived and (archived / "attempts.jsonl").is_file():
        observed = {row["id"]: row for row in
                    map(json.loads, (archived / "attempts.jsonl").read_text(encoding="utf-8").splitlines())}
    rows = [observed.get(job["id"], dict(job, status="NOT_RUN", accepted=False, solver_seconds=None,
                                         total_seconds=None, infrastructure_reason=private_reason))
            for job in jobs]
    (proposal / "attempts.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    from ai_lobpcg.broker import feedback
    atomic(proposal / "summary.json", dict(build="UNKNOWN", state=private_reason, elapsed_seconds=charge, valid=False))
    atomic(proposal / "feedback.json", feedback(arm, rows, "UNKNOWN"))
    atomic(proposal / "manifest.json", manifest(proposal))


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["next", "check", "reserve", "skip"])
    p.add_argument("root", type=Path)
    p.add_argument("args", nargs="*")
    ns = p.parse_args()
    if ns.mode == "next":
        print(json.dumps(next_stage(ns.root)))
    elif ns.mode == "check":
        baseline, holdout, pin = ns.args
        print(json.dumps(registration(ns.root, Path(baseline), Path(holdout), pin)))
    elif ns.mode == "reserve":
        pair, slot, arm = ns.args
        reserve_proposal(ns.root, pair, int(slot), arm)
    else:
        pair, slot, arm, intake, baseline, reason = ns.args
        consume_without_gpu(ns.root, pair, int(slot), arm, Path(intake), Path(baseline), reason)


if __name__ == "__main__":
    cli()
