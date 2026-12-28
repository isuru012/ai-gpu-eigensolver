"""Only Stage P. Registration, read-only verification and protected execution."""
from pathlib import Path
from hashlib import sha256
import json, os, shutil, sys, tempfile, threading, time
import numpy as np
from phase2.run import PRIVATE, REPO, PIN, restricted, read, digest, lock, free_host_bytes
from phase3_mixed_precision.study import fixture,validate,VENDOR
from phase3_review.prepare import payload
from .trace import lines,require,summarize

HERE=Path(__file__).resolve().parent
ROOT=PRIVATE/"phase3-stage-p-v1"
G=2**30
MODES=["M0","M3a","M3b","F17"]
VERSION=read(VENDOR/"source.json")
FILES=["environment.json","integrity.json","worker.json","worker-rows.jsonl","stdout.txt","stderr.txt",
       "call-0.npz","call-1.npz","development.jsonl","operations.json","operands.json","shapes.jsonl"]


def staged(mode):
    require(mode in MODES,"Stage P only")
    code=payload(mode).split(b"\ndef adapter(fn, policy, profile):")[0].decode()
    def replace(old,new):
        nonlocal code
        require(code.count(old)==1,"Instrumentation source drift: "+old)
        code=code.replace(old,new)
    replace("block,r=torch.linalg.qr(block,mode=", 'block,r=labelled("qr",torch.linalg.qr,block,mode=')
    replace("torch.linalg.matrix_rank(r)",'labelled("rank",torch.linalg.matrix_rank,r)')
    replace("e,v=fn(a,k=k,X=block",'e,v=labelled("finish",fn,a,k=k,X=block')
    for first,last,name in (("            fresh=a@x","        if reason or","monitor"),
                            ("    if history:\n        checks","    restart_end=","repair")):
        part=code[code.index(first):code.index(last,code.index(first))]
        indent=first[:len(first)-len(first.lstrip())]
        replace(part,indent+'with record_function("P.'+name+'"):\n'+
                ''.join("    "+line for line in part.splitlines(True)))
    code+='\n'+(HERE/"payload.py").read_text()+'\nlobpcg=capture(lobpcg,'+repr(mode)+')\n'
    compile(code,"solver.py","exec")
    return code.encode()


def registration():
    paths=[*HERE.glob("*.py"),HERE/"Start.ps1",REPO/"phase3_review/design.json",
           REPO/"phase3_review/prepare.py",REPO/"phase3_review/policies.py",REPO/"phase3_review/profile_payload.py",
           REPO/"phase3_mixed_precision/study.py",REPO/"phase3_mixed_precision/config.json",
           REPO/"phase3_mixed_precision/engine.py",REPO/"phase2/run.py",VENDOR/"solver.py",VENDOR/"source.json",
           REPO/"ai_lobpcg/Start-ResearchSession.ps1",REPO/"ai_lobpcg/restricted.py",
           REPO/"ai_lobpcg/Start-RestrictedWorker.ps1",REPO/"ai_lobpcg/worker.py",REPO/"ai_lobpcg/runtime_integrity.py"]
    return dict(runtime=PIN,validators=restricted.validator_fingerprints(REPO),
        hashes={str(p.relative_to(REPO)):digest(p) for p in paths},
        payloads={m:sha256(staged(m)).hexdigest() for m in MODES},
        jobs=[dict(n=n,mode=m) for n in (512,2048,4096) for m in MODES],
        calls=["warmup","capture"],gaps=[.1,.1],orientation=317,seed=171,cap=900,tol=5e-9,
        k=8,width=13,seconds=300,gates=[1e-7,1e-5,1e-8],conditional_excluded=[8192])


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,allow_nan=False,indent=2)


def task(n):
    return dict(device="cuda",torch=VERSION["version"],revision=VERSION["revision"],
        jobs=[dict(id=f"call-{i}",input="a.npz",initial="x.npy",n=n,k=8,block=13,cap=900,
                   tol=5e-9,sparse=False,largest=False,gpu_bytes=2*G) for i in range(2)])


def hashes(data):
    return [sha256(z.tobytes()).hexdigest() for z in data]


def validate_batch(folder,b,data,cuda=True):
    n,m=b["n"],b["mode"]
    a,x,d,u=data
    raw=lines(folder/"worker-rows.jsonl")
    traces=lines(folder/"development.jsonl")
    require(len(raw)==len(traces)==2,"Incomplete batch")
    ops=read(folder/"operands.json")
    products=[p for p in ops if p["kind"]=="operator"]
    require(len(products)>0 and all(p["inputs"]==[p["output"]]*2 and
        p["output"] in ("torch.float32","torch.float64") and p["shapes"][0]==[n,n]
        and p["shapes"][1][0]==n for p in products),"Operand precision or shape")
    for i,(r,t) in enumerate(zip(raw,traces)):
        require(r["status"]=="RETURNED" and r["id"]==f"call-{i}" and t["call"]==i+1
                and t["mode"]==m and not t["autocast"] and t["tf32_override"]!="1"
                and t["backend"]==("ieee" if cuda else "cpu"),"Job or arithmetic mismatch")
        if cuda:
            require(r["free_bytes"]>=2*G and r["peak_reserved_bytes"]>=r["peak_allocated_bytes"]>0,"Memory")
        steps=r["iterations"]
        require(0<steps<=900,"Iteration budget")
        if m=="M0":
            require(t["stages"][0]["steps"]==steps,"M0 steps")
            low,high,checks=0,2*steps+1,0
        else:
            switch=t["switch"]
            require(switch+t["steps64"]==steps and not t["cold"],"Recovery steps")
            checks=0 if m=="F17" else switch//(2 if m=="M3b" else 1)
            require(len(t["history"])==checks and (m!="F17" or switch<=17),"Monitor count")
            low,high=t["products32"],2*t["steps64"]+1+checks
            require(low==2*switch+1,"Low products")
        if i:
            require(len(products)==low+high and sum(p["output"]=="torch.float32" for p in products)==low,
                    "Operator counts")
        with np.load(folder/(r["id"]+".npz"),allow_pickle=False) as z:
            require(z["values"].dtype==z["vectors"].dtype==np.float64,"Output precision")
            result=validate(a,d,u,z["values"],z["vectors"],r["native_count"])
        r.update(result,phase=["warmup","capture"][i],products32=low,products64=high,checks=checks)
    profile=summarize(folder,ops,cuda)
    require(sum(p["monitor"] for p in profile["operator_rows"])==checks,"Monitor attribution")
    return dict(batch=b,inputs=hashes(data),rows=raw,profile=profile)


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
                print(b,"worker receipts",count,"/2",round(time.monotonic()-start),"s")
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
        print(digest(pin),reg["jobs"],"24 calls, 8192 excluded")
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
        group={}
        from .cost import cost,match
        durations=[]
        for i,b in enumerate(reg["jobs"]):
            folder=ROOT/f"batch-{i:03}"
            fresh=reserve(folder)
            if fresh:
                require(live,"Incomplete registration")
                if (ROOT/"PAUSE").exists():
                    print("Paused at",2*i,"/24")
                    return
                require(shutil.disk_usage(ROOT).free>=5*G and free_host_bytes()>=8*G,"Host preflight")
            print(f"{2*i}/24",b,"prepare" if fresh else "verify")
            if previous!=b["n"]:
                data=fixture(b["n"],[.1,.1],171,317)
                previous=b["n"]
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
                require(read(folder/"result.json")==result,"Revalidation mismatch")
            for r in result["rows"]:
                print(r["phase"],r["reason"] or "VALID","iterations",r["iterations"],"warnings",r["warnings"])
            require(all(r["valid"] for r in result["rows"]),"Numerical failure retained")
            print("PROFILE ONLY",cost(result))
            group[b["mode"]]=result
            if len(group)==4:
                for summary in match(group):
                    print("Matched GPU work only",summary)
                group.clear()
            if durations:
                print(2*i+2,"/24 complete, ETA",round(np.mean(durations)*(11-i)),"seconds")
        print("Stage P complete. 24 calls. No ordinary timing inference.")


if __name__=="__main__":
    run(sys.argv[1])
