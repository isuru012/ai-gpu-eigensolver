"""Final-only receipts. Never launch a worker for an existing reservation."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
import threading
import time

from stage_j_execution import dispatch
from stage_j_execution.live import h

RAW = set(h.FILES) | {"trusted-process.json"}
EXPECTED = RAW | {"launch.json","reservation.json","exit.json","result.json"}


def planned(job, prepared, policy, estimate, reg):
    mode, payload = dispatch.payload(policy,job,estimate)
    batch = dict(job,mode=mode)
    return dict(batch=batch,workload=batch,policy=policy,payload=sha256(payload).hexdigest(),
                calibration=asdict(estimate) if estimate else None,registration=reg["pin"],
                inputs={name:h.digest(prepared/name) for name in ("a.npz","x.npy","reference.npz","meta.json")}),payload


def require_reservation(folder, reservation):
    h.require(h.read(folder/"reservation.json")==reservation,f"{folder.name}: reservation identity mismatch")


def inspect_exit(folder):
    code = h.read(folder/"trusted-process.json").get("exit_code")
    h.require(type(code) is int and code==0,f"{folder.name}: missing successful protected process exit")
    return code


def trusted_partial(folder, reservation, prepared, reg):
    """Use complete host receipts only. An ambiguous or failed run stays reserved."""
    require_reservation(folder,reservation)
    h.require((folder/"launch.json").is_file(),f"{folder.name}: reserved batch has no launch receipt; retry blocked")
    metadata = h.read(folder/"launch.json")
    work = Path(metadata["scratch"])
    h.require(work.parent.resolve()==Path(tempfile.gettempdir()).resolve() and
              work.name.startswith("lobpcg-worker-") and not work.is_symlink(),
              f"{folder.name}: unexpected scratch location")
    found = set(h.seal(folder))
    if "failure.json" in found:
        h.require("partial.json" not in found or h.read(folder/"partial.json")==
                  {k:v for k,v in h.seal(folder).items() if k!="partial.json"},
                  f"{folder.name}: partial manifest mismatch")
        raise ValueError(f"{folder.name}: an earlier failure is preserved; inspect failure.json and stderr.txt privately")
    if "exit.json" in found:
        h.require(RAW<=found and h.read(folder/"exit.json")["state"]=="OK",
                  f"{folder.name}: recorded exit is incomplete or failed; inspect private worker receipts")
        inspect_exit(folder)
        return folder
    h.require(work.is_dir() and all((work/name).is_file() for name in RAW),
              f"{folder.name}: protected exit/integrity evidence is incomplete; preserve recorded scratch and reconcile")
    inspect_exit(work)
    for name in ("a.npz","x.npy"):
        h.require(h.digest(work/name)==reservation["inputs"][name],f"{folder.name}: scratch input changed")
    h.require(h.digest(work/"solver.py")==reservation["payload"],f"{folder.name}: scratch solver changed")
    h.require(h.read(work/"integrity.json")==dict(runtime_before=h.PIN,runtime_after=h.PIN,
                                               validator_sha256=reg["validators"]) and
              h.read(work/"worker.json")==h.task(reservation["batch"],h.read(prepared/"meta.json")),
              f"{folder.name}: trusted scratch identity changed")
    for name in RAW & found:
        h.require(h.digest(work/name)==h.digest(folder/name),f"{folder.name}: scratch-copy drift at {name}")
    return work


def copy_worker(work, folder):
    for name in sorted(RAW):
        if (work/name).is_file():
            target = folder/name
            if target.exists():
                h.require(h.digest(target)==h.digest(work/name),f"{folder.name}: changed {name}")
            else:
                # Publish whole files so an interrupted copy can be safely reconciled.
                with tempfile.TemporaryDirectory(prefix="stage-j-copy-",dir=folder.parent.parent) as temp:
                    pending = Path(temp)/name
                    shutil.copyfile(work/name,pending)
                    h.require(h.digest(pending)==h.digest(work/name),f"{folder.name}: archive copy differs")
                    pending.rename(target)


def finish(folder, reservation, prepared, reg):
    before = set(h.seal(folder))
    h.require(before==EXPECTED-{"result.json"} or before==EXPECTED,f"{folder.name}: unexpected receipt inventory")
    inspect_exit(folder)
    if (folder/"result.json").exists():
        saved = h.replay(folder,reservation,prepared,reg)
    else:
        saved = h.check(folder,reservation["batch"],prepared,reg)
        h.save(folder/"result.json",saved)
    h.save(folder/"manifest.json",h.seal(folder))
    return dispatch.summaries(folder,saved)


def replay(folder,reservation,prepared,reg):
    require_reservation(folder,reservation)
    manifest = h.seal(folder)
    if set(manifest)==set(dispatch.FILES):
        # Compatible with any final batch already sealed by the historical dispatcher.
        h.require(h.read(folder/"manifest.json")==manifest,f"{folder.name}: changed legacy batch")
    else:
        h.require(set(manifest)==EXPECTED and h.read(folder/"manifest.json")==manifest,
                  f"{folder.name}: final manifest mismatch")
        inspect_exit(folder)
    saved = h.replay(folder,reservation,prepared,reg)
    return dispatch.summaries(folder,saved)


def recover(folder,reservation,prepared,reg):
    source = trusted_partial(folder,reservation,prepared,reg)
    if source!=folder:
        copy_worker(source,folder)
        h.save(folder/"exit.json",dict(state="OK",process_exit_code=0,seconds=None,transport_seconds=None,
                                      provenance="recovered_trusted_process_and_post_run_integrity"))
    return finish(folder,reservation,prepared,reg)


def execute(folder, reservation, prepared, payload, reg, stop):
    h.require(shutil.disk_usage(folder.parent).free>=5*h.G and h.free_host_bytes()>=8*h.G,
              "Holdout host resource preflight")
    folder.mkdir()
    h.save(folder/"reservation.json",reservation)
    work = Path(tempfile.mkdtemp(prefix="lobpcg-worker-"))
    h.save(folder/"launch.json",dict(scratch=str(work)))
    for name in ("a.npz","x.npy"):
        shutil.copyfile(prepared/name,work/name)
        h.require(h.digest(work/name)==reservation["inputs"][name],"Staged worker input mismatch")
    (work/"solver.py").write_bytes(payload)
    h.require(h.digest(work/"solver.py")==reservation["payload"],"Staged solver mismatch")
    h.save(work/"worker.json",h.task(reservation["batch"],h.read(prepared/"meta.json")))
    started = time.monotonic()
    done = threading.Event()
    def progress():
        while not done.wait(10):
            log = work/"worker-rows.jsonl"
            count = len(log.read_bytes().splitlines()) if log.exists() else 0
            print(f"[Stage J final] {folder.name}: {count}/4 receipts, {time.monotonic()-started:.0f}s",flush=True)
    pulse=threading.Thread(target=progress,daemon=True)
    pulse.start()
    try:
        state, elapsed = h.restricted.run(work,"local",300,stop)
    finally:
        done.set()
        pulse.join()
        copy_worker(work,folder)
    diagnostic=dispatch.worker_diagnostic(folder/"stderr.txt")
    code=h.read(folder/"trusted-process.json").get("exit_code") if (folder/"trusted-process.json").is_file() else None
    h.save(folder/"exit.json",dict(state=state,seconds=elapsed,process_exit_code=code,diagnostic=diagnostic,
                                  transport_seconds=time.monotonic()-started))
    h.require(state=="OK" and type(code) is int and code==0,
              f"{folder.name}: worker {state}, exit {code}, {diagnostic}; retry blocked, inspect private receipts")
    result=finish(folder,reservation,prepared,reg)
    shutil.rmtree(work)
    return result
