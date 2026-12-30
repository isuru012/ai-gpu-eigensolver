"""Protected qualification broker. No CUDA on the researcher side."""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
from phase2.run import PIN, PRIVATE, REPO, read, restricted, digest, atomic, lock, free_host_bytes
from .study import CONFIG, HERE, VENDOR, fixture, stage, schedule, validate

BASE = PRIVATE/"phase3-products-v1"


def identity(kind):
    if CONFIG["k"] != 8 or CONFIG["block"] != 13 or CONFIG["modes"] != ["M0","M1","M2","M3"]:
        raise ValueError("This fixture and gate require k=8, b=13 and four registered controls")
    paths = [*HERE.glob("*.py"), HERE/"Start.ps1", HERE/"config.json",
             REPO/"phase2/run.py", REPO/"ai_lobpcg/restricted.py", VENDOR/"source.json"]
    return dict(schedule=schedule(kind), runtime=PIN, validators=restricted.validator_fingerprints(REPO),
                code={str(p.relative_to(REPO)):digest(p) for p in paths},
                staged={m:hashlib.sha256(stage(m)).hexdigest() for m in CONFIG["modes"]})


def seal(folder):
    return {p.name:digest(p) for p in folder.iterdir() if p.name!="manifest.json"}


def existing(folder,b):
    if not folder.exists():
        return None
    if not (folder/"manifest.json").exists() or read(folder/"manifest.json")!=seal(folder):
        raise ValueError(f"Unsealed or altered reservation {folder}. Reconcile manually, no replay.")
    record=read(folder/"result.json")
    if record["batch"]!=b or len(record["rows"])!=b["reps"]:
        raise ValueError("Batch identity")
    return record


def execute(root,folder,b):
    a,x,d,u=fixture(b["n"],b["gaps"],b["seed"],CONFIG["orientation"])
    inputs=[hashlib.sha256(z.tobytes()).hexdigest() for z in (a,x,d,u)]
    version=read(VENDOR/"source.json")
    jobs=[dict(id=f"call-{i}",input="a.npz",initial="x.npy",n=len(a),k=8,block=13,
               cap=CONFIG["cap"],tol=CONFIG["tol"],sparse=False,largest=False,gpu_bytes=2**30)
          for i in range(b["reps"])]
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as tmp:
        work=Path(tmp)
        np.savez(work/"a.npz",matrix=a)
        np.save(work/"x.npy",x)
        (work/"solver.py").write_bytes(stage(b["mode"]))
        atomic(work/"worker.json",dict(jobs=jobs,device="cuda",torch=version["version"],revision=version["revision"]))
        done=threading.Event()
        start=time.perf_counter()

        def beat():
            while not done.wait(10):
                log=work/"worker-rows.jsonl"
                count=len(log.read_bytes().splitlines()) if log.exists() else 0
                print(b["mode"],b["n"],count,"batch calls",round(time.perf_counter()-start),"seconds")

        thread=threading.Thread(target=beat,daemon=True)
        thread.start()
        try:
            status,seconds=restricted.run(work,"local",300,root/"STOP")
        finally:
            done.set()
            thread.join()
            for p in work.iterdir():
                if p.name in ("integrity.json","environment.json","worker-rows.jsonl","worker.json",
                              "stdout.txt","stderr.txt","precision.jsonl") or p.name.startswith("call-"):
                    shutil.copyfile(p,folder/p.name)
    integrity=read(folder/"integrity.json")
    if any(integrity[key]!=PIN for key in ("runtime_before","runtime_after")):
        raise ValueError("Runtime integrity")
    log=folder/"worker-rows.jsonl"
    raw={r["id"]:r for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    rows=[]
    for i,j in enumerate(jobs):
        r=raw.get(j["id"],dict(id=j["id"],status="MISSING"))
        r.update(valid=False,warmup=i==0)
        if r["status"]=="RETURNED":
            then=time.perf_counter()
            with np.load(folder/(j["id"]+".npz"),allow_pickle=False) as z:
                expected=np.float32 if b["mode"]=="M1" else np.float64
                if z["values"].dtype!=expected:
                    raise TypeError("Unexpected precision")
                r.update(validate(a,d,u,z["values"],z["vectors"],r["native_count"]))
            r["validation_seconds"]=time.perf_counter()-then
            r["valid_seconds"]=r["total_seconds"]+r["validation_seconds"] if r["valid"] else None
        rows.append(r)
    return dict(batch=b,inputs=inputs,worker=status,worker_seconds=seconds,rows=rows)


def inspect_record(folder,record):
    b=record["batch"]
    if record["worker"]!="OK" or any(r["status"]!="RETURNED" for r in record["rows"]):
        for r in record["rows"]:
            print(r["id"],r["status"],r.get("error",""),record["worker"])
        raise RuntimeError(f"Operational failure retained at {folder}")
    info=list(map(json.loads,(folder/"precision.jsonl").read_text().splitlines()))
    if len(info)!=b["reps"]:
        raise ValueError("Diagnostics count")
    a,x,d,u=fixture(b["n"],b["gaps"],b["seed"],CONFIG["orientation"])
    if record["inputs"]!=[hashlib.sha256(z.tobytes()).hexdigest() for z in (a,x,d,u)]:
        raise ValueError("Fixture drift")
    for row,trace in zip(record["rows"],info):
        with np.load(folder/(row["id"]+".npz"),allow_pickle=False) as z:
            result=validate(a,d,u,z["values"],z["vectors"],row["native_count"])
        if "gates" not in result or result["gates"]!=row["gates"] or result["valid"]!=row["valid"]:
            raise ValueError("Independent decision mismatch or malformed result")
        for field in ("residual","backward","eigenvalue","orthogonality","subspace"):
            if not np.isclose(result[field],row[field],rtol=1e-7,atol=1e-15):
                raise ValueError("Recomputed metric mismatch")
        if (trace["mode"]!=b["mode"] or sum(s["steps"] for s in trace["stages"])!=row["iterations"]
                or row["iterations"]>CONFIG["cap"] or trace["stages"][-1]["native"]!=row["native_count"]):
            raise ValueError("Iteration receipt mismatch")
        expected={"M0":["torch.float64"],"M1":["torch.float32"],
                  "M2":["mixed"],"M3":["mixed","torch.float64"]}[b["mode"]]
        if [s["arithmetic"] for s in trace["stages"]]!=expected:
            raise ValueError("Precision schedule mismatch")


def campaign(action,kind):
    root=BASE/kind
    reg=identity(kind)
    if action=="plan":
        print(kind, sum(b["reps"] for b in reg["schedule"]), "calls",reg["schedule"])
        return
    live=action in ("start","resume")
    if live:
        if os.getenv("LOBPCG_RUNTIME_SHA256")!=PIN or not os.getenv("LOBPCG_RESEARCH_PIPE"):
            raise RuntimeError("Protected launcher required")
        if kind=="benchmark":
            campaign("verify","qualification")
        if action=="start":
            root.mkdir(parents=True,exist_ok=False)
            atomic(root/"registration.json",reg)
    if read(root/"registration.json")!=reg:
        raise ValueError("Registration changed")
    rows=[]
    start=time.perf_counter()
    new=0
    total=sum(b["reps"] for b in reg["schedule"])
    seen={}
    with lock(root/"campaign.lock"):
        for i,b in enumerate(reg["schedule"]):
            folder=root/f"batch-{i:03}"
            record=existing(folder,b)
            if record is None:
                if not live:
                    raise ValueError("Incomplete")
                if (root/"STOP").exists():
                    print("Paused before",folder)
                    return
                if free_host_bytes()<2**31 or shutil.disk_usage(root).free<2**30:
                    raise MemoryError("Preflight")
                print(len(rows),"/",total,b)
                folder.mkdir()
                record=execute(root,folder,b)
                if identity(kind)!=reg:
                    raise ValueError("Source changed")
                atomic(folder/"result.json",record)
                atomic(folder/"manifest.json",seal(folder))
                new+=b["reps"]
            inspect_record(folder,record)
            key=(b["n"],tuple(b["gaps"]),b["seed"])
            if seen.setdefault(key,record["inputs"])!=record["inputs"]:
                raise ValueError("Unmatched fixtures")
            for r in record["rows"]:
                rows.append(dict(**b,**r))
                elapsed=time.perf_counter()-start
                print(len(rows),"/",total,b["mode"],r["reason"] or "VALID",
                      "remaining",total-len(rows),"elapsed",round(elapsed),"ETA seconds",
                      round(elapsed*(total-len(rows))/new) if new else "-")
    if action=="analysis":
        with (root/f"analysis-{time.time_ns()}.csv").open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)
        for m in CONFIG["modes"]:
            subset=[r for r in rows if r["mode"]==m and not r["warmup"]]
            valid=[r["valid_seconds"] for r in subset if r["valid"]]
            print(m,len(valid),"/",len(subset),"median valid seconds",np.median(valid) if valid else None)
        from .analysis import compare
        compare(root,rows)
    if kind=="qualification" and any(not r["valid"] for r in rows if r["mode"] in ("M0","M3")):
        raise RuntimeError("Qualification failed. Do not expand.")
    print("Verified",kind,total)


if __name__=="__main__":
    for name in (["qualification","benchmark"] if sys.argv[1]=="plan" else [sys.argv[2]]):
        campaign(sys.argv[1],name)
