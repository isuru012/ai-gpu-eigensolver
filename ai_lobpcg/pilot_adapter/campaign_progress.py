"""Read only the researcher ledgers and worker rows already emitted by the campaign."""
import argparse
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import tempfile
import time

from ai_lobpcg.pilot_adapter.main_registration import schedule


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def rows(path):
    try:
        # The worker flushes completed rows after both measured intervals.
        lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    except (OSError, UnicodeError):
        return []
    result = []
    for line in lines:
        if not line.endswith("\n"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "id" in value:
            result.append(value)
    return result


def digest(path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def elapsed(summary):
    try:
        start, end = [datetime.fromisoformat(summary[key]) for key in ("started_utc", "finished_utc")]
        return max(0, (end - start).total_seconds())
    except (KeyError, TypeError, ValueError):
        return None


def find_job(temp_root, source, since):
    expected = digest(source)
    if expected is None:
        return None
    matching = []
    for job in temp_root.glob("lobpcg-worker-*"):
        try:
            if job.stat().st_mtime >= since and digest(job / "solver.py") == expected:
                matching.append(job)
        except OSError:
            continue
    return max(matching, key=lambda job: job.stat().st_mtime, default=None)


def worker_exited(job):
    """Check the published PID without signalling or changing the worker."""
    if os.name != "nt":
        return False
    try:
        pid = int((job / "worker.pid").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 87  # PID no longer exists
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def reader(root, pilot_root, temp_root, since):
    completed = []
    for folder in root.glob("pair-*/*/proposal-*"):
        if (folder / "manifest.json").is_file() and (folder / "feedback.json").is_file():
            completed.append(folder)
    timing_samples = []
    for folder in completed:
        duration = elapsed(read(folder / "summary.json"))
        generation = read(folder / "agent/model.json").get("elapsed_seconds")
        if duration is not None and isinstance(generation, (int, float)):
            timing_samples.append(duration + generation)
    count = len(completed)
    heading = f"{count}/60 slots closed ({count / 60:.1%})"
    if timing_samples:
        heading += f" | proposal-stage ETA ~{(60-count)*median(timing_samples)/60:.0f} min"
        heading += " (excludes review and finals)"
    events = []
    for folder in sorted(completed):
        summary = read(folder / "summary.json")
        attempts = rows(folder / "attempts.jsonl")
        cpu = read(folder / "cpu-smoke/summary.json")
        integrity = (folder / "integrity.json").exists()
        events.append(f"{folder.relative_to(root)} | {summary.get('state', 'UNKNOWN')} | "
                      f"private validation {sum(row.get('accepted', False) for row in attempts)}/{len(attempts)} "
                      f"| CPU smoke {'passed' if cpu.get('valid') else 'not passed / unavailable'} "
                      f"| integrity receipt {'present' if integrity else 'unavailable'} "
                      "| worker stage closed; feedback sealed")
    for release in sorted(root.glob("pair-*/release-*.json")):
        events.append(f"{release.parent.name} {release.stem} | paired feedback released")
    for turn in schedule():
        pair, slot = turn["pair"], turn["slot"]
        pair_root = root / pair
        if (pair_root / f"release-{slot:03}.json").exists():
            continue
        prefix = f"Pair {int(pair[-2:])}/3 | Round {slot}/10"
        work = {}
        for arm in turn["order"]:
            arm_root = pair_root / arm
            agent = pilot_root / f"LobAgent{arm}" / f"{root.name}-{pair}-{slot:03}"
            model = read(agent / "transcript/model.json")
            intent = arm_root / f"intent-{slot:03}.json"
            proposal = arm_root / f"proposal-{slot:03}"
            evaluation = arm_root / f"evaluation-intent-{slot:03}"
            intake = arm_root / f"intake-{slot:03}"
            work[arm] = (model, intent, proposal, evaluation, intake)
            if proposal in completed:
                continue
            if not intent.exists():
                return f"{heading} | {prefix} | {arm} | awaiting proposal start", events
            if not model and not evaluation.exists() and not intake.exists():
                seconds = max(0, time.time() - intent.stat().st_mtime)
                # An older reservation may have been stopped before its receipt was written.
                if intent.stat().st_mtime < since:
                    return f"{heading} | {prefix} | {arm} | prior proposal interrupted; awaiting reconciliation", events
                return f"{heading} | {prefix} | {arm} | proposal started; running or awaiting exit receipt | {seconds:.0f}s", events
        for arm, (model, intent, proposal, evaluation, intake) in work.items():
            if proposal in completed:
                continue
            label = f"{heading} | {prefix} | {arm}"
            outcome = model.get("outcome", "UNKNOWN")
            elapsed_generation = model.get("elapsed_seconds", "?")
            if not evaluation.exists():
                if outcome != 0:
                    return f"{label} | proposal exited: {outcome} ({elapsed_generation}s)", events
                return f"{label} | proposal completed ({elapsed_generation}s); awaiting manual review", events
            elapsed_eval = max(0, time.time() - evaluation.stat().st_mtime)
            label += f" | evaluation {elapsed_eval:.0f}s"
            if (proposal / "summary.json").exists():
                summary = read(proposal / "summary.json")
                return f"{label} | {summary.get('state', 'finalizing')} | generating feedback and manifest", events
            job = find_job(temp_root, intake / "solver.py", max(since, evaluation.stat().st_mtime - 1))
            cpu = proposal / "cpu-smoke"
            if job is None:
                phase = "CPU smoke / worker initialization" if not (cpu / "summary.json").exists() else "GPU staging or private validation / cleanup"
                return f"{label} | {phase}", events
            task = read(job / "worker.json")
            planned = task.get("jobs", [])
            raw = rows(job / "worker-rows.jsonl")
            device = task.get("device", "worker").upper()
            details = events.copy()
            by_id = {row["id"]: row for row in raw}
            for index, expected in enumerate(planned, 1):
                description = (f"{device} {index}/{len(planned)} {expected['case']} seed={expected['seed']} "
                               f"{expected['phase']} repeat={expected['repeat']}")
                actual = by_id.get(expected["id"])
                if actual:
                    seconds = actual.get("solver_seconds")
                    duration = f" | solver {seconds:.3f}s" if seconds is not None else ""
                    details.append(f"{arm} round {slot} | {description} | {actual.get('status')}{duration}")
                else:
                    if worker_exited(job):
                        phase = "worker exited before all calls; awaiting broker disposition"
                    else:
                        phase = "running next call" if (job / "GO").exists() else "initializing / verifying runtime"
                    return f"{label} | {phase} | {len(raw)}/{len(planned)} complete | {description}", details
            status = ("post-run runtime integrity verified; validation / cleanup"
                      if (job / "integrity.json").exists() else
                      "solver rows complete; awaiting post-run integrity / private validation")
            return f"{label} | {device} {len(raw)}/{len(planned)} | {status}", details
        return f"{heading} | {prefix} | both ledgers closed; awaiting paired feedback release", events
    return f"{heading} | nomination or sealed final evaluation", events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    since = time.time()
    last_status = None
    seen = set()
    heartbeat = 0
    while True:
        try:
            status, details = reader(args.root, args.root.parent.parent, Path(tempfile.gettempdir()), since)
            # Pending ledger writes can race a read. Retry on the next poll.
        except OSError:
            status, details = "Ledger update in progress", []
        for detail in details:
            if detail not in seen:
                print("[progress] " + detail, flush=True)
                seen.add(detail)
        now = time.monotonic()
        stage = re.sub(r"(evaluation |receipt \| )\d+s", r"\1<elapsed>", status)
        waiting_for_review = status.endswith("; awaiting manual review")
        if stage != last_status or (not waiting_for_review and now - heartbeat >= 10):
            print("[progress] " + status, flush=True)
            last_status, heartbeat = stage, now
        if args.once:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
