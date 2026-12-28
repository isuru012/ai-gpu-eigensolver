"""Only Stage S. Registration, read-only verification and protected execution."""
from pathlib import Path
from hashlib import sha256
import json, os, shutil, sys, tempfile, threading, time
import numpy as np
from phase2.run import PRIVATE, REPO, PIN, restricted, read, digest, lock, free_host_bytes
from phase3_mixed_precision.study import fixture,validate,VENDOR
from phase3_review.prepare import payload
from phase3_profile.trace import lines,require
from .selection import nominate

HERE=Path(__file__).resolve().parent
ROOT=PRIVATE/"phase3-stage-s-v1"
G=2**30
MODES=read(REPO/"phase3_review/design.json")["screen"]["modes"]
VERSION=read(VENDOR/"source.json")
FILES=["environment.json","integrity.json","worker.json","worker-rows.jsonl","stdout.txt","stderr.txt",
       "screen.jsonl"]+[f"call-{i}.npz" for i in range(4)]


def schedule():
    rng=np.random.default_rng(4103)
    jobs=[]
    for n in (512,2048,4096):
        for gaps in ([[.1,.1],[.1,.0001],[.0001,.1],[.0001,.0001]] if n==4096 else [[.1,.1]]):
            order=rng.permutation(MODES).tolist()
            for seed,orientation,modes in [(181,327,order),(182,328,order[::-1])]:
                jobs.extend(dict(n=n,seed=seed,orientation=orientation,gaps=gaps,mode=m) for m in modes)
    require(len(jobs)==156 and len(set(MODES))==13,"Screen size")
    return jobs


def staged(mode):
    require(mode in MODES,"Stage S only")
    code=payload(mode).split(b"def adapter(fn, policy, profile):")[0]
    code+=(HERE/"adapter.py").read_bytes()+f"\nlobpcg=screen(lobpcg,{mode!r})\n".encode()
    require(b"torch.profiler" not in code,"Profiler forbidden")
    compile(code,"solver.py","exec")
    return code


def registration():
    paths=[REPO/"phase3_profile/trace.py",*HERE.glob("*.py"),HERE/"Start.ps1",REPO/"phase3_review/design.json",
           REPO/"phase3_review/prepare.py",REPO/"phase3_review/policies.py",REPO/"phase3_review/profile_payload.py",
           REPO/"phase3_mixed_precision/study.py",REPO/"phase3_mixed_precision/config.json",
           REPO/"phase3_mixed_precision/engine.py",REPO/"phase2/run.py",VENDOR/"solver.py",VENDOR/"source.json",
           REPO/"ai_lobpcg/Start-ResearchSession.ps1",REPO/"ai_lobpcg/restricted.py",
           REPO/"ai_lobpcg/Start-RestrictedWorker.ps1",REPO/"ai_lobpcg/worker.py",REPO/"ai_lobpcg/runtime_integrity.py"]
    return dict(runtime=PIN,validators=restricted.validator_fingerprints(REPO),
        hashes={str(p.relative_to(REPO)):digest(p) for p in paths},
        payloads={m:sha256(staged(m)).hexdigest() for m in MODES},
        jobs=schedule(),calls=["warmup","measured","measured","measured"],cap=900,tol=5e-9,
        selection="All 36 measured valid. Geomean cell median ratios to M0 within size, then equal size weights. ID ties. Cold controls excluded.",
        excluded="Stage C, profiling, 8192 and AI",parent_profile="5033ed1212027e4a08a87ca6fa73c2893fcd3c980e8c18214567fd24265b935a",
        k=8,width=13,seconds=300,gates=[1e-7,1e-5,1e-8],conditional_excluded=[8192])


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def task(n):
    return dict(device="cuda",torch=VERSION["version"],revision=VERSION["revision"],
        jobs=[dict(id=f"call-{i}",input="a.npz",initial="x.npy",n=n,k=8,block=13,cap=900,
                   tol=5e-9,sparse=False,largest=False,gpu_bytes=2*G) for i in range(4)])


def hashes(data):
    return [sha256(z.tobytes()).hexdigest() for z in data]


def validate_batch(folder,b,data,cuda=True):
    n,m=b["n"],b["mode"]
    a,x,d,u=data
    raw=lines(folder/"worker-rows.jsonl")
    traces=lines(folder/"screen.jsonl")
    require(len(raw)==len(traces)==4,"Incomplete batch")
    for i,(r,t) in enumerate(zip(raw,traces)):
        require(r["status"]=="RETURNED" and r["id"]==f"call-{i}" and t["index"]==i+1
                and t["mode"]==m and t["backend"]==("ieee" if cuda else "cpu"),"Job mismatch")
        if cuda:
            require(r["free_bytes"]>=2*G and r["peak_reserved_bytes"]>=r["peak_allocated_bytes"]>0,"Memory")
        steps=r["iterations"]
        require(0<steps<=900 and np.shape(t["working_norms"])==(steps,8)
                and np.isfinite(t["working_norms"]).all(),"History mismatch")
        sw=t.get("switch",0)
        if m=="M0":
            require(t["stages"][0]["steps"]==steps,"M0 steps")
        else:
            require(sw+t["steps64"]==steps and 0<sw<=450 and t["cold"]==m.startswith("Cold")
                    and t["products32"]==2*sw+1,"Recovery steps")
            checks=[p[0] for p in t["history"]]
            if m not in ("M3e","M3f"):
                period={"M3a":1,"M3b":2,"M3c":5,"M3d":10,"Pair2":2,"Cold2":2}.get(m,901)
                require(checks==list(range(period,sw+1,period)),"Check cadence")
            require(r["solver_seconds"]>=0 and r["total_seconds"]>=r["solver_seconds"],"Timing")
        then=time.perf_counter()
        with np.load(folder/(r["id"]+".npz"),allow_pickle=False) as z:
            require(z["values"].dtype==z["vectors"].dtype==np.float64,"Precision")
            result=validate(a,d,u,z["values"],z["vectors"],r["native_count"])
        elapsed=time.perf_counter()-then
        r.update(result,warmup=i==0,steps_mixed=sw,steps64=steps-sw,checks=len(t["history"]),
                 switch=sw or None,trigger=t.get("reason"),recovered=result["valid"] if sw else None,
                 validation_seconds=elapsed,valid_seconds=r["total_seconds"]+elapsed if result["valid"] else None)
    return dict(batch=b,inputs=hashes(data),rows=raw)


def compare(saved,current):
    for r,old in zip(current["rows"],saved["rows"]):
        elapsed=old["validation_seconds"]
        require(elapsed>=0 and old["valid_seconds"]==(old["total_seconds"]+elapsed if old["valid"] else None),"Valid cost")
        r.update(validation_seconds=elapsed,valid_seconds=old["valid_seconds"])
        for k in ("residual","backward","eigenvalue","orthogonality","subspace"):
            if k in r:
                require(np.isclose(r[k],old[k],rtol=1e-7,atol=1e-15),"Metric drift")
                r[k]=old[k]
    require(current==saved,"Result drift")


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


def check(folder,b,data,reg):
    require(read(folder/"exit.json")["state"]=="OK","Worker failure")
    require(read(folder/"worker.json")==task(b["n"]),"Task mismatch")
    require(read(folder/"integrity.json")==dict(runtime_before=PIN,runtime_after=PIN,
                                               validator_sha256=reg["validators"]),"Integrity mismatch")
    e=read(folder/"environment.json")
    require(e["torch"]==VERSION["version"] and e["torch_git"]==VERSION["revision"] and
            e["gpu"]=="NVIDIA GeForce RTX 3060 Ti" and e["device"]=="cuda:0" and
            e["worker_account"].lower().endswith("\\lobworker"),"Environment mismatch")
    return validate_batch(folder,b,data)


def seal(folder):
    return {p.name:digest(p) for p in folder.iterdir() if p.name!="manifest.json"}


def reserve(folder):
    if not folder.exists():
        return True
    require((folder/"manifest.json").exists() and read(folder/"manifest.json")==seal(folder),
            "Interrupted or changed reservation. Stop for reconciliation, never replay.")
    require(set(seal(folder))==set(FILES+["exit.json","result.json","reservation.json"]),"Incomplete archive")
    return False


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
        print(digest(pin),"156 batches, 624 calls, Stage S only. Full order in",pin)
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
                    print("Paused at",4*i,"/624")
                    return
                require(shutil.disk_usage(ROOT).free>=5*G and free_host_bytes()>=8*G,"Host preflight")
            print(f"{4*i}/624",b,"prepare" if fresh else "verify")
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
                print(4*i+j+1,"/624",r["id"],r["reason"] or "VALID","steps",r["steps_mixed"],"+",r["steps64"],
                      "checks",r["checks"],"solver s",r["solver_seconds"],"valid s",r["valid_seconds"])
            if durations:
                print(624-4*(i+1),"remaining, elapsed",round(time.monotonic()-session),
                      "s, ETA",round(np.mean(durations)*(155-i)),"s")
        decision=nominate(records)
        dest=ROOT/"selection.json"
        if live and not dest.exists():
            save(dest,decision)
        require(read(dest)==decision,"Selection mismatch")
        print(decision)
        print("Stage S complete. 624 calls. No Stage C launch.")


if __name__=="__main__":
    run(sys.argv[1])
