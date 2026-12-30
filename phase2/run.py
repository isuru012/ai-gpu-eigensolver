"""Phase 2 frozen-source study. Researcher-side preparation and independent checks."""
import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ai_lobpcg import restricted
from ai_lobpcg.runtime_integrity import digest
from gpu_autotune.run import atomic, lock
from gpu_performance.run import free_host_bytes

REPO = Path(__file__).resolve().parents[1]
PRIVATE = Path(r"C:\LOBPCG-Pilot\private")
ROOT = PRIVATE / "phase2-robustness-v1"
MAIN = PRIVATE / "main-reference-81177ad5cc97436da92643b8a71d31a1"
PIN = "80722802e9e80407589fa99b57c59fbed36d148874fcbe7a4aa7cf0d317f812e"
GIB = 2**30
K = 8


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sources():
    vendor = REPO / "ai_lobpcg/vendor"
    result = {"baseline": (vendor/"solver.py", read(vendor/"source.json")["solver.py"])}
    for label, seal in read(MAIN/"frozen-nominations.json").items():
        file = MAIN/label/"nomination.json"
        record = read(file)
        if digest(file) != seal:
            raise ValueError("Phase 1 nomination changed")
        result[label.replace("/", "-")] = Path(record["solver"]), record["sha256"]
    for path, sha in result.values():
        if digest(path) != sha:
            raise ValueError("Frozen source changed")
    return result


def fixtures(out):
    rng = np.random.default_rng(20261213)
    q, r = np.linalg.qr(rng.standard_normal((512,512)))
    q *= np.sign(np.diag(r))
    np.save(out/"basis.npy", q[:, :K])
    for seed in [101,103,107]:
        np.save(out/f"x{seed}.npy", np.random.default_rng(seed).standard_normal((13,512)).T.copy())
    diagnostics = []
    for family in ("separated","wide","narrow"):
        target = np.linspace(.3,1,K) if family=="separated" else [.3,.4,.5,.6,.8,.8,1,1]
        d = np.r_[target, 1.0001 if family=="narrow" else 1.1, np.linspace(1.2,2,503)]
        a = (q*d) @ q.T
        a = (a+a.T)/2
        for exponent in [-10,0,10]:
            cell = f"{family}_{exponent}"
            matrix, values = np.ldexp(a,exponent), np.ldexp(d,exponent)
            actual = np.linalg.eigvalsh(matrix)
            errors = [np.max(abs(actual-values))/values[-1],
                      np.linalg.norm(matrix@q[:,:K]-q[:,:K]*values[:K],2)/values[-1],
                      np.linalg.norm(q.T@q-np.eye(512),"fro")]
            if not np.all(np.isfinite(errors)) or max(errors)>1e-12:
                raise ValueError(f"Reference check failed for {cell}")
            np.savez(out/f"{cell}.npz",matrix=matrix,values=values)
            diagnostics.append(dict(cell=cell,reference_errors=errors,gap=values[K]-values[K-1],
                                    norm=actual[-1]))
    return diagnostics


def schedule(names):
    batches=[]
    def add(stage,cell,seed,tol,name,reps):
        batches.append(dict(stage=stage,cell=cell,seed=seed,tol=tol,name=name,reps=reps))
    for cell in ("wide_-10","narrow_10"):
        for tol in (5e-9,5e-10):
            add("qualification",cell,101,tol,"baseline",2)
    rng=np.random.default_rng(109)
    for family in ("separated","wide","narrow"):
        for exp in (-10,0,10):
            order=list(rng.permutation(list(names)))
            for seed,sequence in ((103,order),(107,order[::-1])):
                for name in sequence:
                    add("benchmark",f"{family}_{exp}",seed,5e-9,str(name),3)
    return batches


def identity():
    paths=[Path(__file__),REPO/"phase2/Start.ps1",REPO/"phase2/report.py",REPO/"PHASE2_NUMERICAL_ROBUSTNESS_PROTOCOL.md",
           REPO/"ai_lobpcg/Start-ResearchSession.ps1",REPO/"ai_lobpcg/restricted.py",
           REPO/"ai_lobpcg/Start-RestrictedWorker.ps1"]
    return {str(p.relative_to(REPO)):digest(p) for p in paths}


def register():
    src=sources()
    ROOT.mkdir(exist_ok=False)
    inputs=ROOT/"inputs"
    inputs.mkdir()
    budget=schedule(src)
    assert [sum(b["reps"] for b in budget if b["stage"]==stage) for stage in ("qualification","benchmark")]==[8,378]
    diagnostics=fixtures(inputs)
    atomic(ROOT/"registration.json",dict(code=identity(),sources={n:h for n,(_,h) in src.items()},
           schedule=budget,inputs={p.name:digest(p) for p in inputs.iterdir()},references=diagnostics,
           validators=restricted.validator_fingerprints(REPO),runtime=PIN))
    print("Registered 8 qualification and 378 conditional benchmark calls",flush=True)


def validate(a,d,u,x,v):
    if v.shape!=(K,) or x.shape!=(512,K) or any(t.dtype!=np.float64 or not np.isfinite(t).all() for t in (v,x)):
        raise ValueError("Malformed eigenpairs")
    idx=np.argsort(v)
    x,v=x[:,idx],v[idx]
    if np.linalg.matrix_rank(x)!=K:
        raise ValueError("Rank-deficient block")
    residual=np.linalg.norm(a@x-x*v,axis=0)
    err=np.abs(v-d[:K])
    orth=float(np.linalg.norm(x.T@x-np.eye(K),"fro"))
    eta=residual/((d[-1]+abs(v))*np.linalg.norm(x,axis=0))
    q=np.linalg.qr(x)[0]
    angle=float(np.linalg.norm(q-u@(u.T@q),2))
    metrics=dict(residual=float(max(residual)),eigen_error=float(max(err)),orth=orth,
                 backward=float(max(eta)),relative_eigen_error=float(max(err)/d[-1]),angle=angle,
                 separation=float(d[K]-max(v)),gap=float(d[K]-d[K-1]))
    if not all(np.isfinite(list(metrics.values()))):
        raise ValueError("Nonfinite metrics")
    return dict(metrics,absolute_pass=bool(max(residual)<=1e-7 and max(err)<=1e-5 and orth<=1e-8),
                scaled_pass=bool(max(eta)<=1e-8 and max(err)/d[-1]<=1e-7 and orth<=1e-8 and angle<=1e-4))


def batch_run(folder,b,src,reg):
    start=time.perf_counter()
    inp=ROOT/"inputs"
    matrix=inp/(b["cell"]+".npz")
    initial=inp/f"x{b['seed']}.npy"
    version=read(REPO/"ai_lobpcg/vendor/source.json")
    with np.load(matrix) as z:
        a,d=z["matrix"],z["values"]
    u=np.load(inp/"basis.npy")
    jobs=[dict(id=f"call-{i}",input="operator.npz",initial="initial.npy",n=512,k=K,block=13,
               cap=900,tol=b["tol"],sparse=False,largest=False,gpu_bytes=GIB) for i in range(b["reps"])]
    rows=[]
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as tmp:
        work=Path(tmp)
        for source,dest,sha in [(src,"solver.py",reg["sources"][b["name"]]),
                                (matrix,"operator.npz",reg["inputs"][matrix.name]),
                                (initial,"initial.npy",reg["inputs"][initial.name])]:
            shutil.copyfile(source,work/dest)
            if digest(work/dest)!=sha:
                raise ValueError("Staging checksum mismatch")
        atomic(work/"worker.json",dict(jobs=jobs,device="cuda",torch=version["version"],revision=version["revision"]))
        finished=threading.Event()
        def heartbeat():
            while not finished.wait(10):
                log=work/"worker-rows.jsonl"
                count=len(log.read_bytes().splitlines()) if log.exists() else 0
                print(f"  {b['name']} {b['cell']} seed {b['seed']}: {count}/{len(jobs)} worker receipts, {time.perf_counter()-start:.0f}s",flush=True)
        monitor=threading.Thread(target=heartbeat,daemon=True)
        monitor.start()
        try:
            state,elapsed=restricted.run(work,"local",300,ROOT/"STOP")
        finally:
            finished.set()
            monitor.join()
            for name in ("environment.json","integrity.json","stdout.txt","stderr.txt","worker-rows.jsonl"):
                if (work/name).is_file():
                    shutil.copyfile(work/name,folder/name)
        integrity=read(folder/"integrity.json")
        if integrity["validator_sha256"]!=reg["validators"] or any(integrity[k]!=PIN for k in ("runtime_before","runtime_after")):
            raise ValueError("Integrity mismatch")
        log=folder/"worker-rows.jsonl"
        raw={r["id"]:r for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
        for i,j in enumerate(jobs):
            r=raw.get(j["id"],dict(id=j["id"],status="MISSING"))
            r.update(phase="warmup" if i==0 else "measured",batch_state=state)
            if r["status"]=="RETURNED":
                path=folder/(j["id"]+".npz")
                shutil.copyfile(work/path.name,path)
                then=time.perf_counter()
                with np.load(path,allow_pickle=False) as z:
                    try:
                        r.update(validate(a,d,u,z["vectors"],z["values"]))
                    except ValueError as error:
                        r.update(validation_error=str(error),scaled_pass=False,absolute_pass=False)
                r.update(validation_seconds=time.perf_counter()-then,native=r["native_count"]>=K)
                r["valid"]=r["native"] and r["scaled_pass"]
                r["charged_solution_seconds"]=r["total_seconds"]+r["validation_seconds"]
            rows.append(r)
    return dict(batch=b,state=state,worker_seconds=elapsed,wall_seconds=time.perf_counter()-start,rows=rows)


def run():
    if not os.environ.get("LOBPCG_RESEARCH_PIPE") or os.environ.get("LOBPCG_RUNTIME_SHA256")!=PIN:
        raise RuntimeError("Use the protected Phase 2 launcher")
    reg=read(ROOT/"registration.json")
    src=sources()
    if (reg["code"]!=identity() or reg["validators"]!=restricted.validator_fingerprints(REPO)
            or reg["sources"]!={n:h for n,(_,h) in src.items()} or reg["schedule"]!=schedule(src)):
        raise ValueError("Registration changed")
    for name,h in reg["inputs"].items():
        if digest(ROOT/"inputs"/name)!=h:
            raise ValueError("Fixture changed")
    quals=[]
    with lock(ROOT/"campaign.lock"):
        for i,b in enumerate(reg["schedule"]):
            if i==4:
                from phase2.report import write
                write("qualification.csv",[dict(x["batch"],**r) for x in quals for r in x["rows"]])
                if not all(x["state"]=="OK" and all("angle" in r for r in x["rows"]) for x in quals):
                    raise RuntimeError("Qualification infrastructure or diagnostic gate failed")
                if not all(r["valid"] for x in quals[:2] for r in x["rows"]) or not any(r["valid"] for x in quals[2:] for r in x["rows"]):
                    raise RuntimeError("Qualification convergence/accuracy gate failed")
            folder=ROOT/f"batch-{i:03}"
            seal_at_start=(folder/"manifest.json").exists()
            if folder.exists():
                seal=read(folder/"manifest.json") if (folder/"manifest.json").exists() else None
                if not seal or any(digest(folder/name)!=h for name,h in seal.items()) or "result.json" not in seal:
                    raise RuntimeError(f"Reconcile interrupted reservation {folder}; no replay")
                result=read(folder/"result.json")
                if result["batch"]!=b:
                    raise ValueError("Reservation mismatch")
            else:
                if (ROOT/"STOP").exists():
                    return
                if free_host_bytes()<GIB or shutil.disk_usage(ROOT).free<2*GIB:
                    raise RuntimeError("Host memory/disk preflight failed before reservation")
                folder.mkdir()
                print(f"Batch {i+1}/{len(reg['schedule'])}: {b}",flush=True)
                result=batch_run(folder,b,src[b["name"]][0],reg)
                atomic(folder/"result.json",result)
                atomic(folder/"manifest.json",{p.name:digest(p) for p in folder.iterdir()})
                print(result["state"],[(r["status"],r.get("native"),r.get("scaled_pass")) for r in result["rows"]],flush=True)
            if i<4:
                quals.append(result)
            if (ROOT/"STOP").exists():
                return
            if result["state"]=="INTERRUPTED" and not seal_at_start:
                return
        from phase2.report import report
        report()


if __name__=="__main__":
    mode=argparse.ArgumentParser()
    mode.add_argument("action",choices=["register","run"])
    if mode.parse_args().action=="register":
        register()
    else:
        run()
