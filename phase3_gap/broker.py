"""Registered Stage G runner, using the Stage S protected worker contract."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import json
import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np

from phase2.run import PRIVATE, REPO, PIN, restricted, read, digest, lock, free_host_bytes
from phase3_profile.trace import require
from phase3_screen import broker as screen
from phase3_confirm import broker as confirm
from .fixtures import CASES, fixture

HERE = Path(__file__).resolve().parent
ROOT = PRIVATE / "phase3-stage-g-targeted-v1"
G = 2**30
MODES = ("M0", "F17", "F25", "M3d")
FILES = screen.FILES
task, check, compare, staged, save = screen.task, screen.check, screen.compare, screen.staged, screen.save
reserve, seal, hashes = screen.reserve, screen.seal, screen.hashes
C_PIN = "c467e0686a7e37cd4f3993b574e6528139633b72dcbd40725f3175a74f80e753"


def schedule():
    rng = np.random.default_rng(73503)
    jobs = []
    for case in rng.permutation(CASES):
        draws = [(6501, 6601), (6502, 6602)]
        if case in ("wide", "local"):
            draws += [(6501, 6602), (6502, 6601)]
        order = rng.permutation(MODES).tolist()
        for i, (rotation, seed) in enumerate(draws):
            jobs.extend(dict(n=4096, case=str(case), orientation=rotation, seed=seed, mode=mode)
                        for mode in (order if i % 2 == 0 else order[::-1]))
    require(len(jobs) == 64, "Budget mismatch")
    return jobs


def registration():
    previous = confirm.registration()
    require(digest(confirm.ROOT / "registration.json") == C_PIN and
            read(confirm.ROOT / "registration.json") == previous, "Confirmation identity")
    summary = confirm.ROOT / "confirmation.json"
    require(all(row["valid_measured"] == 48 and row["matched"] == 16
                for row in read(summary).values()), "Confirmation incomplete")
    files = [*HERE.glob("*.py"), HERE / "Start.ps1", REPO / "STAGE_G_TARGETED_PROTOCOL.md"]
    return dict(runtime=PIN, validators=previous["validators"], parent=C_PIN,
                confirmation_sha256=digest(summary),
                hashes={**previous["hashes"], **{str(p.relative_to(REPO)): digest(p) for p in files}},
                jobs=schedule(), payloads={m: sha256(staged(m)).hexdigest() for m in MODES},
                calls=previous["calls"], k=8, width=13, seconds=300, cap=900,
                tol=5e-9, gates=previous["gates"], analysis="See STAGE_G_TARGETED_PROTOCOL.md")


def summarize(records):
    require(len(records) == 64, "Incomplete Stage G")
    validity = {mode: dict(valid_measured=sum(row["valid"] and not row["warmup"]
                       for record in records if record["batch"]["mode"] == mode
                       for row in record["rows"]), planned_measured=48)
                for mode in MODES}
    cells = {}
    for record in records:
        job = record["batch"]
        key = (job["case"], job["orientation"], job["seed"])
        measured = [row for row in record["rows"] if not row["warmup"]]
        require(len(measured) == 3, "Missing measurements")
        cells.setdefault(key, {})[job["mode"]] = {
            clock: median(row[clock] for row in measured)
            for clock in ("valid_seconds", "solver_seconds", "total_seconds")
        } if all(row["valid"] for row in measured) else None
    contrasts = []
    for (case, orientation, seed), methods in cells.items():
        reference_case = "local" if case == "effective" else "wide"
        if case == "wide":
            continue
        ref = cells[(reference_case, orientation, seed)]
        current = [methods[m] for m in ("F25", "F17")]
        control = [ref[m] for m in ("F25", "F17")]
        effect = None
        if all(current + control):
            effect = float(np.log(current[0]["valid_seconds"] / current[1]["valid_seconds"])
                           - np.log(control[0]["valid_seconds"] / control[1]["valid_seconds"]))
        contrasts.append(dict(case=case, reference=reference_case, orientation=orientation,
                              seed=seed, log_ratio_contrast=effect))
    return dict(validity=validity, contrasts=contrasts,
                cells=[dict(case=k[0], orientation=k[1], seed=k[2], methods=v) for k,v in cells.items()])


def collect(folder,b,data,reg):
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as tmp:
        work=Path(tmp)
        np.savez(work/"a.npz",matrix=data[0])
        np.save(work/"x.npy",data[1])
        (work/"solver.py").write_bytes(staged(b["mode"]))
        require(digest(work/"solver.py")==reg["payloads"][b["mode"]],"Staged source")
        save(work/"worker.json",task(b["n"]))
        start=time.monotonic()
        done=threading.Event()
        def progress():
            while not done.wait(10):
                log=work/"worker-rows.jsonl"
                count=len(log.read_bytes().splitlines()) if log.exists() else 0
                print(b,"worker receipts",count,"/4",round(time.monotonic()-start),"s")
        pulse=threading.Thread(target=progress,daemon=True)
        pulse.start()
        try:
            state,elapsed=restricted.run(work,"local",300,ROOT/"STOP")
        finally:
            done.set()
            pulse.join()
            for name in FILES:
                if (work/name).is_file():
                    shutil.copyfile(work/name,folder/name)
        save(folder/"exit.json",dict(state=state,seconds=elapsed))
        require(state=="OK",state)




def run(action):
    reg=registration()
    pin=HERE/"registration.json"
    if action=="register":
        save(pin,reg)
        with (HERE/"registration.sha256").open("x") as f:
            f.write(digest(pin)+"\n")
        return
    require(read(pin)==reg and digest(pin)==(HERE/"registration.sha256").read_text().strip(),"Registration drift")
    if action=="plan":
        print(digest(pin),"64 batches, 256 calls, Stage G only. Full order in",pin)
        return
    if action=="pause":
        (ROOT/"PAUSE").touch(exist_ok=True)
        return
    if action not in ("start","resume","verify"):
        raise ValueError(action)
    live=action!="verify"
    if live:
        require(os.getenv("LOBPCG_RUNTIME_SHA256")==PIN and os.getenv("LOBPCG_RESEARCH_PIPE"),"Protected session")
    if action=="start":
        ROOT.mkdir(exist_ok=False)
        save(ROOT/"registration.json",reg)
    require(read(ROOT/"registration.json")==reg,"Private registration mismatch")
    with lock(ROOT/"campaign.lock"):
        if action=="resume" and (ROOT/"PAUSE").exists():
            (ROOT/"PAUSE").rename(ROOT/f"pause-{time.time_ns()}")
        previous=None
        records=[]
        session=time.monotonic()
        durations=[]
        for i,b in enumerate(reg["jobs"]):
            folder=ROOT/f"batch-{i:03}"
            fresh=reserve(folder)
            if fresh:
                require(live,"Incomplete registration")
                if (ROOT/"PAUSE").exists():
                    print("Paused at",4*i,"/256")
                    return
                require(shutil.disk_usage(ROOT).free>=5*G and free_host_bytes()>=8*G,"Host preflight")
            print(f"{4*i}/256",b,"prepare" if fresh else "verify")
            if previous!=(b["n"],b["seed"],b["orientation"],b["case"]):
                data=fixture(b["n"],b["case"],b["seed"],b["orientation"])
                previous=(b["n"],b["seed"],b["orientation"],b["case"])
            reservation=dict(batch=b,inputs=hashes(data),registration=digest(pin))
            if fresh:
                require(registration()==reg,"Source changed")
                if (ROOT/"PAUSE").exists():
                    print("Paused before reservation",i)
                    return
                folder.mkdir()
                save(folder/"reservation.json",reservation)
                start=time.monotonic()
                try:
                    collect(folder,b,data,reg)
                    require(registration()==reg,"Source changed")
                    result=check(folder,b,data,reg)
                    save(folder/"result.json",result)
                    save(folder/"manifest.json",seal(folder))
                    reserve(folder)
                except BaseException as err:
                    save(folder/"failure.json",dict(error=str(err),type=type(err).__name__))
                    save(folder/"partial.json",seal(folder))
                    raise
                durations.append(time.monotonic()-start)
            else:
                require(read(folder/"reservation.json")==reservation,"Reservation mismatch")
                result=check(folder,b,data,reg)
                saved=read(folder/"result.json")
                compare(saved,result)
                result=saved
            records.append(result)
            for j,r in enumerate(result["rows"]):
                print(4*i+j+1,"/256",r["id"],r["reason"] or "VALID","steps",r["steps_mixed"],"+",r["steps64"],
                      "checks",r["checks"],"solver s",r["solver_seconds"],"valid s",r["valid_seconds"])
            if durations:
                print(256-4*(i+1),"remaining, elapsed",round(time.monotonic()-session),
                      "s, ETA",round(np.mean(durations)*(63-i)),"s")
        decision=summarize(records)
        dest=ROOT/"feasibility.json"
        if live and not dest.exists():
            save(dest,decision)
        require(read(dest)==decision,"Summary mismatch")
        print(decision)
        print("Stage G complete. 256 calls. No follow-on launch.")


if __name__=="__main__":
    run(sys.argv[1])
