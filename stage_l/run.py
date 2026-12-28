"""Sequential CUDA batch controller shared by Windows and Linux."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from statistics import median

import numpy as np
from scipy import sparse
from stage_k.common import ROOT,GIB,digest,inventory,read,require,save
from stage_k import frozen,staging
from gpu_application.fixtures import validate
from phase3_transfer.fixtures import LIMITS


def estimate(m,mixed):
    matrix=24*m["nnz"] if m["sparse"] else 8*m["n"]**2
    low=(24 if m["sparse"] else 4)*m["nnz"]
    return matrix+(low if mixed else 0)+32*8*m["n"]*m["block"]+2*GIB


def source(method,m,bundle,memory_ok=True,cost=None):
    if method.startswith("J:"):
        require(m["k"]==8 and m["block"]==13 and m["case"] in bundle["costs"],"Frozen J matched workloads only")
        return frozen.payload(bundle["nominations"][method[2:]]["policy"],m,
                              frozen.profile(bundle["costs"][m["case"]]))
    mode=("F17" if not m["sparse"] and m["n"]>=4096 else "M0") if method=="size" else method
    if method=="K":
        require(cost is not None,"Frozen development calibration required")
        mode="M0"
        if memory_ok and cost["cast"]+cost["repair"]+17*cost["mixed"]+cost["finish17"]*cost["fp64"] < cost["baseline"]*cost["fp64"]:
            mode="K"
    text=staging.staged("M3d" if mode=="K" else mode).decode()
    text=text.replace('k!=8 or X.shape!=(len(a),13)','not 0<k<=X.shape[1] or X.shape[0]!=len(a)')
    text=text.replace('w.R[:,:8]','w.R[:,:kw["k"]]')
    if mode=="K":
        text=text.replace("due=fixed is None and step%period==0","due=step%5==0")
        line="            history.append((step,high,gap))"
        require(text.count(line)==1,"Monitor landmark")
        text=text.replace(line,'''            if history and reason is None:
                old = history[-1][1].tolist()
                current = high.tolist()
                if not extend(K_COST,old,current,step,float(tol)*float(w.fvars["A_norm"]),
                              state.setdefault("forecasts",[])):
                    reason = "cost"
'''+line)
        text+="\n"+(ROOT/"stage_k/model.py").read_text(encoding="utf8")+f"\nK_COST = {cost!r}\n"
    compile(text,"solver.py","exec")
    return ("M3d" if mode=="K" else mode),text.encode()


def fixtures(folder):
    if (folder/"manifest.json").exists():
        require(read(folder/"manifest.json")==inventory(folder,("manifest.json",)),"Fixture manifest drift")
    m=read(folder/"meta.json")
    x=np.load(folder/"x.npy",allow_pickle=False)
    m={**m,"case":folder.name,"n":x.shape[0],"block":x.shape[1],"k":8,"largest":False,"sparse":False,**m}
    if "nnz" not in m:
        from phase3_transfer.fixtures import CASES
        _,m["largest"],m["sparse"]=CASES[m["case"]]
        m["nnz"]=m["n"]**2
        if m["sparse"]:
            with np.load(folder/"a.npz",allow_pickle=False) as f: m["nnz"]=len(f["data"])
    return m


def operator(folder,m):
    if (folder/"matrix.npy").exists():
        return np.load(folder/"matrix.npy",mmap_mode="c",allow_pickle=False)
    with np.load(folder/"a.npz",allow_pickle=False) as f:
        return (f["indices"],f["data"]) if m["sparse"] else f["matrix"]


def validate_export(folder,m,path):
    a=operator(folder,m)
    if m["sparse"]: a=sparse.coo_matrix((a[1],a[0]),shape=(m["n"],m["n"])).tocsr()
    with np.load(folder/"reference.npz",allow_pickle=False) as ref, np.load(path,allow_pickle=False) as out:
        v=validate(a,out["values"],out["vectors"],ref["values"],ref["vectors"],m["norm"],LIMITS,m["largest"])
    return v


def worker(batch):
    import importlib.util
    import torch
    torch.set_num_threads(1)
    job=read(batch/"reservation.json")
    folder=Path(job["fixture"])
    m=fixtures(folder)
    require(torch.__version__=="2.11.0+cu126" and torch.version.cuda=="12.6" and
            torch.version.hip is None and torch.cuda.device_count()==1,"Pinned CUDA environment or device")
    prop=torch.cuda.get_device_properties(0)
    expected=job["hardware"]
    names={"3060ti":"RTX 3060 Ti","3090":"RTX 3090","a100":"A100"}
    require(names[expected] in prop.name and
            torch.cuda.get_device_capability()==((8,0) if expected=="a100" else (8,6)) and
            ("MIG" not in prop.name and prop.total_memory>=38*GIB if expected=="a100" else prop.name.endswith(names[expected])),
            "Registered full GPU required")
    torch.backends.cuda.matmul.fp32_precision="ieee"
    free,_=torch.cuda.mem_get_info()
    method=job["method"]
    cost=job.get("cost")
    mode,code=source(method,m,job.get("bundle"),free>=estimate(m,True),cost)
    require(free>=estimate(m,mode!="M0"),"Insufficient live VRAM")
    require(not os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),"Remove external precision override")
    if os.name=="nt":
        import ctypes
        # MEMORYSTATUSEX. All capacity fields follow two DWORDs.
        class Memory(ctypes.Structure):
            _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(f"v{i}",ctypes.c_uint64) for i in range(7)]
        status=Memory()
        status.length=ctypes.sizeof(status)
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)),"Host memory check")
        host=status.v1
    else:
        from stage_k.common import free_host
        host=free_host()
    require(host>=2*estimate(m,mode!="M0"),"Insufficient available host memory")
    (batch/"solver.py").write_bytes(code)
    save(batch/"environment.json",dict(gpu=prop.name,free=free,vram=prop.total_memory,torch=torch.__version__,
        revision=torch.version.git_version,platform=platform.platform(),mode=mode,
        mixed_memory_eligible=free>=estimate(m,True),solver_sha256=sha256(code).hexdigest()))
    spec=importlib.util.spec_from_file_location("stage_k_solver",batch/"solver.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    a=operator(folder,m)
    x=np.load(folder/"x.npy",allow_pickle=False)
    sync=torch.cuda.synchronize
    for i in range(4):
        require(not (batch/"STOP").exists(),"Interrupted at a solver-call boundary")
        sync()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        d=(torch.sparse_coo_tensor(*a,(m["n"],m["n"]),device="cuda").coalesce() if m["sparse"] else
           torch.as_tensor(a,device="cuda"))
        initial=torch.as_tensor(x,device="cuda")
        counts={}
        def track(w):
            counts.update(iterations=w.ivars["istep"],native=w.ivars["converged_count"])
        sync()
        begin=time.perf_counter()
        with torch.no_grad():
            e,v=module.lobpcg(d,k=m["k"],X=initial,largest=m["largest"],niter=900,tol=m["tol"],method="ortho",tracker=track)
        sync()
        solver=time.perf_counter()-begin
        require(e.device==v.device==torch.device("cuda",0),"Wrong result device")
        vals,vec=e.cpu().numpy(),v.cpu().numpy()
        total=time.perf_counter()-start
        np.savez(batch/f"call-{i}.npz",values=vals,vectors=vec)
        save(batch/f"call-{i}.json",dict(**counts,solver_seconds=solver,total_seconds=total,warmup=i==0,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
        if i==0 and job.get("probe"):
            from phase3_calibrate.probes import timed
            block=initial[:,:m["k"]]
            def monitor():
                return torch.linalg.vector_norm(d@block,dim=0).max().item()
            summary={key:median(r["wall_seconds"] for r in timed(fn,d.device,3))
                     for key,fn in (("cast",d.float),("monitor",monitor))}
            low=d.float()
            block32=initial.float()
            probes={key:timed(fn,d.device,3) for key,fn in
                    (("product64",lambda:d@initial),("product32",lambda:low@block32),
                     ("cast_product32",lambda:(low@initial.float()).double()))}
            save(batch/"operator-probes.json",probes)
            save(batch/"probe.json",summary)
        del d,initial,e,v


def seal(batch):
    job=read(batch/"reservation.json")
    folder=Path(job["fixture"])
    m=fixtures(folder)
    rows=[]
    for i in range(4):
        p=batch/f"call-{i}.json"
        if not p.exists():
            rows.append(dict(call=i,status="NOT_RUN"))
            continue
        row=read(p)
        begin=time.perf_counter()
        metrics=validate_export(folder,m,batch/f"call-{i}.npz")
        seconds=time.perf_counter()-begin
        valid=not metrics["failures"] and metrics["subspace_sine"] is not None and row["native"]>=m["k"]
        row.update(call=i,status="VALID" if valid else "NONCONVERGED" if row["native"]<m["k"] else "INVALID",
                   validation_seconds=seconds,valid_seconds=row["total_seconds"]+seconds if valid else None,
                   metrics=metrics)
        rows.append(row)
    if not (batch/"results.json").exists(): save(batch/"results.json",rows)
    save(batch/"manifest.json",inventory(batch,("manifest.json",)))


def replay(batch):
    require(read(batch/"manifest.json")==inventory(batch,("manifest.json",)),"Batch changed")
    job=read(batch/"reservation.json")
    folder=Path(job["fixture"])
    require(job["inputs"]==inventory(folder),"Input identity")
    for row in read(batch/"results.json"):
        if "metrics" in row:
            actual=validate_export(folder,fixtures(folder),batch/f"call-{row['call']}.npz")
            for field in LIMITS:
                np.testing.assert_allclose(actual[field],row["metrics"][field],rtol=1e-7,atol=1e-14)
            for field in ("subspace_sine","backward_errors"):
                if actual[field] is not None and row["metrics"][field] is not None:
                    np.testing.assert_allclose(actual[field],row["metrics"][field],rtol=1e-7,atol=1e-14)
                else:
                    require(actual[field]==row["metrics"][field],"Missing diagnostic drift")
            valid=not actual["failures"] and actual["subspace_sine"] is not None and row["native"]>=fixtures(folder)["k"]
            require(actual["failures"]==row["metrics"]["failures"] and valid==(row["status"]=="VALID"),
                    "Numerical decision drift")


def campaign(args):
    plan=read(args.plan)
    root=args.output.resolve()
    if args.action=="plan":
        for j in plan: print(j["fixture"],j["method"],round(estimate(fixtures(Path(j["fixture"])),True)/GIB,2),"GiB")
        print(len(plan)*4,"call slots")
        return
    root.mkdir(exist_ok=True)

    from stage_k.lock import lock
    with lock(root/".lock"):
        from stage_l.package import pins
        identity=dict(plan=digest(args.plan),sources=pins(),inputs={
            str(Path(j["fixture"]).resolve()):inventory(Path(j["fixture"]).resolve()) for j in
            {r["fixture"]:r for r in plan}.values()})
        pin=root/"registration.json"
        if pin.exists(): require(read(pin)==identity,"Campaign identity changed")
        else:
            require(args.action=="run" and not list(root.glob("batch-*")),"Missing registration")
            save(pin,identity)
        for i,j in enumerate(plan):
            batch=root/f"batch-{i:03}"
            f=Path(j["fixture"]).resolve()
            job={**j,"fixture":str(f),"inputs":identity["inputs"][str(f)]}
            if batch.exists():
                require(read(batch/"reservation.json")==job,"Reservation changed")
                if args.action=="reconcile" and not (batch/"manifest.json").exists():
                    require(args.worker_stopped,"Confirm recorded worker and descendants have exited")
                    if (batch/"exit.json").exists():
                        seal(batch)
                    else:
                        require(not (batch/"results.json").exists(),"Existing results require manual verification")
                        save(batch/"results.json",[dict(call=i,status="UNSCORED_INTERRUPTED",
                             receipt=(batch/f"call-{i}.json").exists()) for i in range(4)])
                        save(batch/"manifest.json",inventory(batch,("manifest.json",)))
                    return
                require((batch/"manifest.json").exists(),f"{batch}: incomplete; preserve, reconcile before resume")
                replay(batch)
                continue
            if args.action=="reconcile": return
            require(args.action=="run","Missing planned batch")
            require(args.deadline and time.time()+args.timeout+90<args.deadline,"Insufficient remaining instance time")
            if (root/"PAUSE").exists(): return
            batch.mkdir()
            save(batch/"reservation.json",job)
            print(f"{i+1}/{len(plan)} {f.name} {j['method']}",flush=True)
            with (batch/"worker.log").open("xb") as log:
                child=subprocess.Popen([sys.executable,"-B","-m","stage_l.run","worker",str(batch)],stdout=log,stderr=subprocess.STDOUT)
                save(batch/"process.json",dict(pid=child.pid,host=platform.node(),started_epoch=time.time()))
                started=time.monotonic()
                try:
                    while child.poll() is None and time.monotonic()-started<args.timeout:
                        try: child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            print(f"{len(list(batch.glob('call-*.json')))}/4 calls recorded",flush=True)
                    state="RETURNED" if child.poll()==0 else "ERROR" if child.poll() is not None else "TIMEOUT"
                except KeyboardInterrupt:
                    state="INTERRUPTED"
                finally:
                    if child.poll() is None: child.kill()
                    child.wait()
            save(batch/"exit.json",dict(state=state,code=child.returncode))
            seal(batch)
            if state!="RETURNED": return


if __name__=="__main__":
    if sys.argv[1]=="worker":
        worker(Path(sys.argv[2]))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("action",choices=("plan","run","verify","reconcile"))
        p.add_argument("plan",type=Path)
        p.add_argument("output",type=Path)
        p.add_argument("--worker-stopped",action="store_true")
        p.add_argument("--deadline",type=int)
        p.add_argument("--timeout",type=int,default=600)
        campaign(p.parse_args())
