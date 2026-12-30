"""Use the pinned Stage J Windows broker and protected task/validator contract."""
from pathlib import Path
import shutil
import threading
import tempfile
from time import monotonic,perf_counter

import numpy as np
from scipy.sparse import coo_matrix

from stage_k.common import digest, inventory, read, require, save, GIB
from stage_l.run import estimate
from stage_j_execution import dispatch
from phase3_profile.trace import lines
from stage_n.design import render

h=dispatch.h
FILES=tuple(f for f in h.FILES if f!="call-3.npz")+("trusted-process.json","worker.pid")


def task(meta):
    config=h.task(dict(n=meta["n"],largest=False,sparse=meta["sparse"]),meta)
    config["jobs"]=config["jobs"][:3]
    for job in config["jobs"]:
        job["gpu_bytes"]=estimate(meta,True)
    return config


def collect(folder,fixture,label,cost,fitted,validators,stop):
    meta=read(fixture/"meta.json")
    _,source=render(label,meta,cost,fitted)
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as temp:
        scratch=Path(temp)
        save(folder/"scratch.json",dict(path=str(scratch)))
        for name in ("a.npz","x.npy"):
            shutil.copyfile(fixture/name,scratch/name)
            require(digest(fixture/name)==digest(scratch/name),"Protected staging drift")
        (scratch/"solver.py").write_bytes(source)
        save(scratch/"worker.json",task(meta))
        start=monotonic()
        done=threading.Event()
        def pulse():
            while not done.wait(10):
                f=scratch/"worker-rows.jsonl"
                try:
                    count=len(f.read_bytes().splitlines()) if f.is_file() else 0
                except OSError:
                    count=0
                print(f"  worker {count}/3 receipts | {monotonic()-start:.0f}s",flush=True)
        monitor=threading.Thread(target=pulse,daemon=True)
        monitor.start()
        try:
            state,elapsed=h.restricted.run(scratch,"local",300,stop)
            process=read(scratch/"trusted-process.json") if (scratch/"trusted-process.json").exists() else {}
        finally:
            done.set()
            monitor.join()
            for name in FILES:
                if (scratch/name).is_file():
                    shutil.copyfile(scratch/name,folder/name)
        integrity=read(folder/"integrity.json")
        require(integrity==dict(runtime_before=h.PIN,runtime_after=h.PIN,validator_sha256=validators),
                "Protected runtime or validator changed")
        exit_code=process.get("exit_code")
        save(folder/"exit.json",dict(state=state,seconds=elapsed,process_exit_code=exit_code,
            diagnostic=dispatch.worker_diagnostic(folder/"stderr.txt"),wall_seconds=monotonic()-start))


def evaluate(folder,fixture,label,cost,fitted,validators,prior=None):
    """Validate scored receipts without trusting a worker-supplied decision."""
    meta=read(fixture/"meta.json")
    mode,_=render(label,meta,cost,fitted)
    require(read(folder/"worker.json")==task(meta),"Protected task mismatch")
    require(read(folder/"integrity.json")==dict(runtime_before=h.PIN,runtime_after=h.PIN,
            validator_sha256=validators),"Protected integrity receipt")
    exit=read(folder/"exit.json")
    raw=lines(folder/"worker-rows.jsonl") if (folder/"worker-rows.jsonl").exists() else []
    traces=lines(folder/"screen.jsonl") if (folder/"screen.jsonl").exists() else []
    require(len(raw)<=3 and len(traces)<=3,"Exceeded registered GPU slots")
    if exit["state"]=="OK":
        require(exit["process_exit_code"]==0 and len(raw)==3,"Missing protected exit evidence")
    env=read(folder/"environment.json") if (folder/"environment.json").exists() else None
    if env is not None:
        require(env["torch"]=="2.11.0+cu126" and env["torch_git"]=="70d99e998b4955e0049d13a98d77ae1b14db1f45"
                and env["device"]=="cuda:0" and env["gpu"]=="NVIDIA GeForce RTX 3060 Ti"
                and env["worker_account"].casefold().endswith("\\lobworker"),"Worker environment drift")
    with np.load(fixture/"a.npz",allow_pickle=False) as src:
        a=(coo_matrix((src["data"],src["indices"]),shape=(meta["n"],meta["n"])).tocsr()
           if meta["sparse"] else src["matrix"])
    with np.load(fixture/"reference.npz",allow_pickle=False) as ref:
        values,basis=ref["values"],ref["vectors"]
    rows=[]

    for i in range(3):
        if i>=len(raw):
            rows.append(dict(call=i,execution="NOT_RUN",valid=False,solver_seconds=None,total_seconds=None))
            continue
        r=raw[i]
        require(r["id"]==f"call-{i}" and r["status"] in ("RETURNED","ERROR","INTERRUPTED","SKIPPED"),"Worker call receipt")
        row=dict(call=i,execution=r["status"],solver_seconds=r["solver_seconds"],
                 total_seconds=r["total_seconds"],valid=False)
        if r["status"]=="RETURNED" and exit["state"]=="OK":
            require(env is not None and 0<r["solver_seconds"]<=r["total_seconds"]
                    and 0<r["iterations"]<=900,"Worker timing or iteration receipt")
            trace=next(t for t in traces if t["index"]==i+1)

            require(trace["index"]==i+1 and trace["mode"]==mode and trace["backend"]=="ieee","Trace identity")
            mixed=trace.get("switch") or 0
            finish=trace.get("steps64",r["iterations"])
            require(mixed+finish==r["iterations"],"Precision iterations")
            start=perf_counter()
            with np.load(folder/f"call-{i}.npz",allow_pickle=False) as export:
                ev,v=export["values"],export["vectors"]
                require(ev.shape==(8,) and v.shape==basis.shape and ev.dtype==v.dtype==np.float64,
                        "Malformed FP64 export")
                metrics=h.validate(a,ev,v,values,basis,meta["norm"],h.LIMITS,False)
            duration=perf_counter()-start if prior is None else prior[i]["validation_seconds"]
            fields=h.validation_fields(metrics,r["native_count"])
            row.update(**fields, native_count=r["native_count"],iterations=r["iterations"],mode=mode,
                steps_mixed=mixed,steps64=finish,switch_reason=trace.get("reason"),
                fp64_history=trace["history"],forecasts=trace.get("forecasts",[]),
                peak_reserved_bytes=r["peak_reserved_bytes"],peak_allocated_bytes=r["peak_allocated_bytes"],
                margin={k:(metrics[k]/v if np.isfinite(metrics[k]) else None) for k,v in h.LIMITS.items()},
                validation_seconds=duration,valid_seconds=r["total_seconds"]+duration if fields["valid"] else None)
        rows.append(row)
    # An error can occur after a solver trace but before a trusted export.
    return rows

