"""Only Stage C. Registration, read-only verification and protected execution."""
from pathlib import Path
from hashlib import sha256
import json, os, shutil, sys, tempfile, threading, time
import numpy as np
from phase2.run import PRIVATE, REPO, PIN, restricted, read, digest, lock, free_host_bytes
from phase3_mixed_precision.study import fixture,validate,VENDOR
from phase3_review.prepare import payload
from phase3_profile.trace import lines,require
from phase3_screen import broker as screen
from .summary import summarize

HERE=Path(__file__).resolve().parent
ROOT=PRIVATE/"phase3-stage-c-v1"
G=2**30
MODES=["M0","F17","M3d"]
FILES=screen.FILES
task,check,compare,staged,save=screen.task,screen.check,screen.compare,screen.staged,screen.save
reserve,seal,hashes=screen.reserve,screen.seal,screen.hashes
S_PIN="4c97a2ac0830b5625f6ea4ecda86e1feef3645f82d092c445c4b22fbdb062460"
S_NOM="a8fa22c69b680ca68c434615f20e04d49ccf789c63e7237c1116bccd3519ec04"


def schedule():
    design=read(REPO/"phase3_review/design.json")["confirmation"]
    require(design["seeds"]==[173,174] and design["orientation"]==318 and
            design["sizes"]==[2048,4096] and design["warmups"]==1 and design["measured"]==3,
            "Changed confirmation design")
    jobs=[]
    for n in design["sizes"]:
        for i,gaps in enumerate(design["gaps"]):
            j=(i+design["sizes"].index(n))%3
            modes=MODES[j:]+MODES[:j]
            for seed,order in zip(design["seeds"],[modes,modes[::-1]]):
                jobs.extend(dict(n=n,gaps=gaps,seed=seed,orientation=318,mode=m) for m in order)
    require(len(jobs)==48,"Confirmation budget")
    return jobs


def registration():
    parent=screen.registration()
    selection=screen.ROOT/"selection.json"
    require(digest(screen.ROOT/"registration.json")==S_PIN and parent==read(screen.ROOT/"registration.json")
            and digest(selection)==S_NOM and read(selection)["fixed"]=="F17"
            and read(selection)["monitored"]=="M3d","Frozen parent mismatch")
    files=[*HERE.glob("*.py"),HERE/"Start.ps1",REPO/"STAGE_C_CONFIRMATION_PROTOCOL.md"]
    return dict(runtime=PIN,validators=parent["validators"],parent=S_PIN,nomination=S_NOM,
                hashes={**parent["hashes"],**{str(p.relative_to(REPO)):digest(p) for p in files}},
                jobs=schedule(),payloads={m:parent["payloads"][m] for m in MODES},
                calls=parent["calls"],k=8,width=13,seconds=300,cap=900,tol=5e-9,gates=parent["gates"],
                analysis="Fixed nominees, no reselection. Complete paired medians and validity.")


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
        print(digest(pin),"48 batches, 192 calls, Stage C only. Full order in",pin)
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
                    print("Paused at",4*i,"/192")
                    return
                require(shutil.disk_usage(ROOT).free>=5*G and free_host_bytes()>=8*G,"Host preflight")
            print(f"{4*i}/192",b,"prepare" if fresh else "verify")
            if previous!=(b["n"],b["seed"],b["orientation"],b["gaps"]):
                data=fixture(b["n"],b["gaps"],b["seed"],b["orientation"])
                previous=(b["n"],b["seed"],b["orientation"],b["gaps"])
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
                print(4*i+j+1,"/192",r["id"],r["reason"] or "VALID","steps",r["steps_mixed"],"+",r["steps64"],
                      "checks",r["checks"],"solver s",r["solver_seconds"],"valid s",r["valid_seconds"])
            if durations:
                print(192-4*(i+1),"remaining, elapsed",round(time.monotonic()-session),
                      "s, ETA",round(np.mean(durations)*(47-i)),"s")
        decision=summarize(records)
        dest=ROOT/"confirmation.json"
        if live and not dest.exists():
            save(dest,decision)
        require(read(dest)==decision,"Summary mismatch")
        print(decision)
        print("Stage C complete. 192 calls. No follow-on launch.")


if __name__=="__main__":
    run(sys.argv[1])

