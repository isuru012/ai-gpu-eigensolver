"""Read-only extraction of verified cost-only timings and forecast errors."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from stage_k.common import read,require,digest,inventory
import numpy as np
from scipy import sparse
from scipy.linalg import subspace_angles
from stage_k.run import operator,estimate,source
from stage_l.package import pins
from stage_k.run import replay
from stage_l_ablation.preflight import verify

def collect(work,plan,run,gpu,out):
    verify(work,plan,gpu)
    jobs=read(plan)
    reg=read(run/"registration.json")
    require(reg["plan"]==digest(plan) and reg["sources"]==pins(),"Run registration identity")
    inputs={}
    operators={}
    batches=sorted(run.glob("batch-*"))
    require(len(batches)==len(jobs)==24,"Expected complete ablation")
    calls=[]
    forecasts=[]
    for b,job in zip(batches,jobs):
        res=read(b/"reservation.json")
        for k in ("label","cost","hardware","source_pin","method"):
            require(res[k]==job[k],"Batch policy drift")
        require(Path(res["fixture"]).resolve()==Path(job["fixture"]).resolve(),"Batch fixture drift")
        folder=Path(res["fixture"])
        if folder not in inputs:
            inputs[folder]=inventory(folder)
        require(res=={**job,"fixture":str(folder),"inputs":inputs[folder]} and
                reg["inputs"][str(folder)]==inputs[folder],"Input or reservation identity")
        replay(b)
        if folder not in operators:
            m=read(folder/"meta.json")
            op=operator(folder,m)
            if m["sparse"]:op=sparse.coo_matrix((op[1],op[0]),shape=(m["n"],m["n"])).tocsr()
            with np.load(folder/"reference.npz",allow_pickle=False) as ref:
                operators[folder]=(m,op,ref["values"],ref["vectors"])
        m,a,target,basis=operators[folder]
        rows=read(b/"results.json")
        traces=[json.loads(x) for x in (b/"screen.jsonl").read_text().splitlines()] if (b/"screen.jsonl").exists() else []
        require(len(rows)==4,"Call slots")
        env=read(b/"environment.json") if (b/"environment.json").exists() else {}
        if env:
            expected_gpu={"3060ti":"NVIDIA GeForce RTX 3060 Ti","3090":"NVIDIA GeForce RTX 3090"}
            memory=env["free"]>=estimate(m,True)
            mode,payload=source("K",m,None,memory,job["cost"])
            require(env["gpu"]==expected_gpu[gpu] and env["torch"]=="2.11.0+cu126" and
                    env["revision"]=="70d99e998b4955e0049d13a98d77ae1b14db1f45" and
                    env["mixed_memory_eligible"]==memory and env["mode"]==mode and
                    payload==(b/"solver.py").read_bytes() and
                    env["solver_sha256"]==digest(b/"solver.py"),"Worker or payload identity")
        for j,r in enumerate(rows):
            require(r["call"]==j,"Call slot identity")
            if "metrics" in r:
                raw=read(b/f"call-{j}.json")
                require(all(r[k]==v for k,v in raw.items()) and r["warmup"]==(j==0) and
                        0<r["solver_seconds"]<=r["total_seconds"],"Original timing receipt")
                require(r["valid_seconds"]==(r["total_seconds"]+r["validation_seconds"] if r["status"]=="VALID" else None),
                        "Valid-time arithmetic")
                with np.load(b/f"call-{j}.npz",allow_pickle=False) as x:e,v=x["values"],x["vectors"]
                require(e.shape==target.shape and v.shape==basis.shape and
                        e.dtype==v.dtype==np.float64 and np.isfinite(e).all() and np.isfinite(v).all(),"FP64 export")
                order=np.argsort(e)[::-1] if m["largest"] else np.argsort(e)
                e,v=e[order],v[:,order]
                residual=np.linalg.norm(a@v-v*e,axis=0)
                err=float(max(abs(e-target)))
                orth=float(np.linalg.norm(v.T@v-np.eye(len(e)),"fro"))
                rank=np.linalg.matrix_rank(v)==len(e)
                angle=float(max(np.sin(subspace_angles(v,basis)))) if rank else None
                metrics=r["metrics"]
                np.testing.assert_allclose([max(residual),err,orth],[metrics["maximum_absolute_residual"],
                    metrics["maximum_absolute_eigenvalue_error"],metrics["orthogonality_error_frobenius"]],
                    rtol=1e-7,atol=2e-14)
                np.testing.assert_allclose(residual/((m["norm"]+abs(e))*np.linalg.norm(v,axis=0)),
                    metrics["backward_errors"],rtol=1e-7,atol=2e-14)
                if rank:np.testing.assert_allclose(angle,metrics["subspace_sine"],rtol=1e-7,atol=2e-14)
                else:require(metrics["subspace_sine"] is None,"Rank diagnostic")
                expected="NONCONVERGED" if r["native"]<len(e) else "VALID" if rank and max(residual)<=1e-7 and err<=1e-5 and orth<=1e-8 else "INVALID"
                require(expected==r["status"],"Independent gate mismatch")
                t=traces[j]
                require(t["index"]==j+1 and t["mode"]==env["mode"] and t["backend"]=="ieee" and
                        t.get("switch",0)+t.get("steps64",r["iterations"])==r["iterations"],"Trace identity")
            t=traces[j] if len(traces)>j and j==int(r["call"]) and "metrics" in r else {}
            ident=dict(gpu=gpu,fixture=Path(job["fixture"]).name,label=job["label"],call=j,warmup=j==0)
            switch=t.get("switch")
            call={**ident,**{k:r.get(k) for k in ("status","solver_seconds","total_seconds","validation_seconds",
                         "valid_seconds","iterations","peak_reserved")},
                  **{k:job["cost"][k] for k in ("fp64","mixed","cast","repair","monitor")},
                  "mode":env.get("mode"),"memory_fit":env.get("mixed_memory_eligible"),
                  "switch":switch,"finish":t.get("steps64"),"trigger":t.get("reason"),"checks":len(t.get("history",[]))}
            for k in ("maximum_absolute_residual","maximum_absolute_eigenvalue_error","orthogonality_error_frobenius","subspace_sine"):
                call[k]=r.get("metrics",{}).get(k)
            call["backward"]=max((x for x in r.get("metrics",{}).get("backward_errors",[]) if x is not None),default=None)
            calls.append(call)
            for f in t.get("forecasts",[]):
                actual=t["steps64"] if f["step"]==switch else None
                forecasts.append(dict(**ident,**f,observed_finishing=actual,
                                      signed_error=f["fp64_now"]-actual if actual is not None else None))
    out.mkdir()
    groups={}
    for r in calls:
        if not r["warmup"]: groups.setdefault((r["fixture"],r["label"]),[]).append(r)
    cells=[]
    for (name,label),rows in groups.items():
        c=dict(gpu=gpu,fixture=name,label=label,valid=sum(r["status"]=="VALID" for r in rows))
        for k in ("solver_seconds","total_seconds","valid_seconds","iterations","switch","finish"):
            v=[r[k] for r in rows if r[k] is not None]
            c[k]=median(v) if len(v)==3 else None
            if k.endswith("_seconds") and len(v)==3:
                c[k+"_range"]=max(v)-min(v)
        cells.append(c)
    for name,rows in (("calls",calls),("forecasts",forecasts),("medians",cells)):
        with (out/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("work","plan","run"):p.add_argument(k,type=Path)
    p.add_argument("gpu",choices=("3060ti","3090"));p.add_argument("out",type=Path)
    collect(**vars(p.parse_args()))


