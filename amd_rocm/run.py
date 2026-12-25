"""Sequential Linux runner with durable reservations and explicit reconciliation."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from amd_rocm.common import QUALIFICATION_INTERRUPTED, digest, inventory, read, require, resources, save
from amd_rocm.fixtures import FORMATS, verify as verify_fixtures
from amd_rocm.package import identity
from amd_rocm.plans import schedule, source
from amd_rocm.validation import rows

TIMEOUT = 1200
QUALIFICATION_TIMEOUT = 300


@contextmanager
def lock(root):
    import fcntl
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def process(batch, budget):
    command = [sys.executable, "-B", "-m", "amd_rocm.worker", str(batch)]
    with (batch / "process.log").open("xb") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(batch / "process.json", dict(pid=child.pid, boot_id=boot()))
        started = time.monotonic()
        state = "EXIT"
        try:
            while child.poll() is None:
                elapsed = time.monotonic()-started
                count = len(list(batch.glob("call-*.json")))
                print(f"{batch.name}: running {elapsed:.0f}s, {count}/4 calls recorded", flush=True)
                if elapsed >= budget:
                    state = "TIMEOUT"
                    break
                try:
                    child.wait(timeout=min(10, budget-elapsed))
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt:
            state = "INTERRUPTED"
        finally:
            if child.poll() is None:
                (batch / "STOP").touch()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        save(batch / "exit.json", dict(exit_code=child.returncode, state=state,
                                       seconds=time.monotonic()-started))
        return state


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def seal(batch, job):
    # Only the host computes independent metrics. Missing measurements are not fabricated.
    result = batch / "results.json"
    if not result.exists():
        save(result, rows(batch, job))
    else:
        require(rows(batch, job, read(result)) == read(result), "Unsealed output validation discrepancy")
    save(batch / "manifest.json", inventory(batch, ("manifest.json",)))


def replay(batch, job, revalidate=False):
    require(read(batch / "reservation.json") == job, f"Reservation mismatch: {batch.name}")
    require(digest(batch / "solver.py") == job["solver_sha256"], "Payload identity mismatch")
    require(read(batch / "manifest.json") == inventory(batch, ("manifest.json",)),
            f"Batch changed: {batch.name}")
    result = read(batch / "results.json")
    if revalidate:
        require(rows(batch, job, result) == result, f"Independent CPU verification differs: {batch.name}")
    return result


def establish(args, jobs):
    root, fixture = args.root, args.fixture.resolve()
    pin = {"fixture":str(fixture), "fixtures_sha256":digest(fixture/"manifest.json"),
           "sources":identity(), "stage":args.stage, "schedule":jobs,
           "policy_bundle_sha256":digest(args.bundle) if args.bundle else None,
           "calibration_sha256":digest(args.calibration) if args.calibration else None}
    registration = root / "registration.json"
    if registration.exists():
        require(read(registration)==pin, "Registration changed; preserve the old campaign")
    else:
        require(args.action=="run" and {p.name for p in root.iterdir()}=={".lock"}, "Missing registration")
        save(registration, pin)
    return digest(registration)


def jobs_and_paths(args, jobs, registration):
    for i, definition in enumerate(jobs):
        batch = args.root / f"batch-{i:03}"
        mode, payload = source(definition)
        from hashlib import sha256
        job = dict(definition, mode=mode, fixture=str(args.fixture.resolve()), position=i,
                   registration=registration, solver_sha256=sha256(payload).hexdigest())
        yield batch, job, payload


def check_worker_environment(root, batch):
    if (batch / "environment.json").exists():
        require(read(root / "environment.json") == read(batch / "environment.json"), "Runtime identity drift")


def campaign(args, jobs):
    fixture = verify_fixtures(args.fixture)
    required_identity = {"h", "i", "transfer", "recalibrate"}
    if args.stage in required_identity:
        require(fixture["identity"] in {"exact-nvidia-stage-h","matched-recipe"}, "Wrong fixtures")
    elif args.stage == "qualification":
        require(fixture["identity"] == "synthetic-qualification", "Wrong qualification fixtures")
    else:
        require(fixture["identity"]=="amd-extension", "Wrong extension fixtures")
    if args.action == "run":
        args.root.mkdir(parents=True, exist_ok=True)
    with lock(args.root):
        registration = establish(args, jobs)
        if args.action == "run":
            from amd_rocm.worker import compatible
            import torch
            torch.set_num_threads(1)
            env = compatible()
            runtime = args.root / "environment.json"
            pip_report = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
            packages = args.root / "packages.json"
            if runtime.exists():
                require(read(runtime)==env and packages.is_file() and read(packages)==pip_report,
                        "ROCm worker environment changed")
            else:
                save(runtime, env)
                save(packages, pip_report)
        beginnings = time.monotonic()
        counts = []
        plan = list(jobs_and_paths(args,jobs,registration))
        prefixes = {batch.name for batch, _, _ in plan if batch.exists()}
        require(prefixes == {batch.name for batch, _, _ in plan[:len(prefixes)]}, "Noncontiguous reservations")
        require(prefixes == {p.name for p in args.root.glob("batch-*")}, "Unknown batch")
        for index, (batch, job, payload) in enumerate(plan):
            if (batch / "manifest.json").exists():
                check_worker_environment(args.root, batch)
                counts.extend(replay(batch,job,args.action=="verify"))
                continue
            if args.action == "verify":
                raise ValueError(f"Unsealed or missing batch: {batch}")
            if args.action == "reconcile":
                if not batch.exists():
                    break
                require(read(batch / "reservation.json")==job and digest(batch/"solver.py")==job["solver_sha256"],
                        "Partial reservation provenance mismatch")
                receipt = batch / "process.json"
                if receipt.exists():
                    state = read(receipt)
                    require(state["boot_id"]!=boot() or not Path(f"/proc/{state['pid']}").exists(),
                            "Verify the recorded worker has exited")
                else:
                    require(not (batch/"process.log").exists() and not any(batch.glob("call-*"))
                            and not (batch/"environment.json").exists(),
                            "Possible worker startup without a process receipt; verify manually")
                if not (batch / "exit.json").exists():
                    save(batch / "exit.json", dict(state="INTERRUPTED_UNOBSERVED", exit_code=None, seconds=None))
                check_worker_environment(args.root, batch)
                seal(batch,job)
                print("Sealed surviving receipts; missing calls remain NOT_RUN.", flush=True)
                return
            require(not batch.exists(), f"Partial batch {batch}. Reconcile first.")
            remain = args.deadline.timestamp() - time.time()
            timeout = QUALIFICATION_TIMEOUT if args.stage == "qualification" else TIMEOUT
            if (args.root / "PAUSE").exists() or remain < timeout+120:
                print(f"Paused before {batch.name}, remaining clock {remain:.0f}s", flush=True)
                return
            batch.mkdir()
            save(batch / "reservation.json", job)
            (batch / "solver.py").write_bytes(payload)
            elapsed = time.monotonic()-beginnings
            print(f"{index}/{len(plan)} batches, {4*index} scheduled call slots closed; "
                  f"session {elapsed:.0f}s; {job['case']} {job['mode']}", flush=True)
            state = process(batch,timeout)
            check_worker_environment(args.root, batch)
            if job.get("stop_after_warmup"):
                require(state == "EXIT" and read(batch / "exit.json")["exit_code"] == QUALIFICATION_INTERRUPTED,
                        "Qualification worker did not reach the deliberate interruption")
                print("Deliberate post-warmup worker exit. Reconcile this unsealed batch.", flush=True)
                return
            seal(batch,job)
            counts.extend(replay(batch,job))
            if state != "EXIT" or any(row["status"]!="RETURNED" for row in counts[-4:]):
                print(f"Stopped after {batch.name}; terminal records retained. Inspect process.log before resume.", flush=True)
                return
        if args.action == "reconcile":
            print("No partial batch.")
            return
        require(digest(args.fixture / "manifest.json")==read(args.root/"registration.json")["fixtures_sha256"]
                and verify_fixtures(args.fixture)==fixture
                and identity()==read(args.root/"registration.json")["sources"],
                "Fixture or source identity drift during campaign")
        summary = dict(registration=registration, environments={name:digest(args.root/name) for name in
                       ("environment.json","packages.json")}, batches={
            b.name:digest(b/"manifest.json") for b, _, _ in plan})
        out = args.root / "terminal.json"
        if out.exists():
            require(read(out)==summary, "Terminal manifest differs")
        else:
            require(args.action=="run","Missing terminal manifest")
            save(out, summary)
        print(f"{len(plan)} batches verified; {len(counts)} calls accounted for", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan","run","verify","reconcile"))
    p.add_argument("stage", choices=("qualification","h","i","large","transfer","recalibrate"))
    p.add_argument("--root", type=Path)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--deadline", type=datetime.fromisoformat)
    args=p.parse_args()
    if args.stage == "qualification":
        require(args.bundle is None and args.calibration is None, "Qualification uses synthetic inputs only")
    jobs=schedule(args.stage,args.bundle,args.calibration)
    if args.action=="plan":
        full_batches = sum(not job.get("stop_after_warmup") for job in jobs)
        print(json.dumps(dict(stage=args.stage, calls=4*len(jobs), measured=3*full_batches, jobs=[
            {**job,"memory_bytes":resources(FORMATS[job["case"]][0],
                 7*FORMATS[job["case"]][0] if FORMATS[job["case"]][2] else 0,FORMATS[job["case"]][2])}
            for job in jobs]), indent=2))
    else:
        require(args.root is not None and args.fixture is not None, "--root and --fixture required")
        if args.action=="run":
            require(args.deadline is not None and args.deadline.utcoffset()==timezone.utc.utcoffset(None),
                    "Set an explicit UTC instance deadline")
            require(os.environ.get("AMD_ALLOCATION_EPOCH","").isdigit(),
                    "Set AMD_ALLOCATION_EPOCH to provider allocation time")
            allocation = int(os.environ["AMD_ALLOCATION_EPOCH"])
            limit = 2 if args.stage == "qualification" else 40
            require(allocation <= time.time() and args.deadline.timestamp() <= allocation+limit*3600,
                    f"Instance deadline exceeds the {limit}-hour limit")
        campaign(args,jobs)


if __name__=="__main__":
    main()
