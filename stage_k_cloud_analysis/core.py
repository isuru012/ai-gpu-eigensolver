"""Read-only Stage K replay and derived CSV/figures."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np
from scipy import sparse
from scipy.linalg import subspace_angles
from stage_k.common import digest,inventory,read,require,save
from stage_k.run import fixtures,operator

CLOCKS=("solver_seconds","total_seconds","valid_seconds")
METRICS=("residual","backward","eigenvalue","orthogonality","subspace")

def table(path,rows):
    with path.open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def audit(root,out,cloud=False):
    rows,forecasts,summary,pins=[],[],[],{}
    layout=[(n,n,c) for n,c in (("q512",2),("q8192",2),("cloud-dev8192",2),("matched8192",6),("q16384",2),("fresh16384",6))] if cloud else [("qualification","q",2),("development","dev",2),("eval","eval",5)]
    costs=root/"plans/frozen-local.json" if cloud else root/"cost.json"
    for stage,plan_name,count in layout:
        directory=root/"runs"/stage if cloud else root/stage
        plan_path=(root/"plans" if cloud else root)/(plan_name+".json")
        expected=read(plan_path)
        registration=read(directory/"registration.json")
        require(registration["plan"]==digest(plan_path),"Plan drift")
        pins[stage]={"registration":digest(directory/"registration.json"),"batches":{}}
        paths=sorted(directory.glob("batch-*"))
        require(len(paths)==len(expected)==count,"Batch inventory")
        for path,job in zip(paths,expected):
            require(read(path/"manifest.json")==inventory(path,("manifest.json",)),"Batch manifest")
            pins[stage]["batches"][path.name]=digest(path/"manifest.json")
            reserved=read(path/"reservation.json")
            archived_path=reserved["fixture"]
            folder=root/job["fixture"] if cloud else Path(archived_path)
            require(reserved=={**job,"fixture":archived_path,"inputs":inventory(folder)} and
                    registration["inputs"][archived_path]==reserved["inputs"],"Reservation or input drift")
            if cloud:
                require(archived_path.replace("\\","/").endswith("/"+job["fixture"]),"Archived fixture path drift")
                require(all(read(root/"PORTABLE_MANIFEST.json").get(k)==v for k,v in registration["sources"].items()),
                        "Portable source manifest drift")
            label=job.get("label",job["method"])
            if job["method"]=="K":
                profile=root/"plans/cloud-cost.json" if label=="K-cloud" else costs
                require(job["cost"]==read(profile) and job["source_pin"]==digest(profile),
                        "Frozen model receipt changed")
            m=fixtures(folder)
            a=operator(folder,m)
            if m["sparse"]: a=sparse.coo_matrix((a[1],a[0]),shape=(m["n"],m["n"])).tocsr()
            with np.load(folder/"reference.npz",allow_pickle=False) as r: ref,basis=r["values"],r["vectors"]
            env=read(path/"environment.json")
            require(digest(path/"solver.py")==env["solver_sha256"],"Solver payload drift")
            if cloud:
                require(env["gpu"]=="NVIDIA GeForce RTX 3090" and env["torch"]=="2.11.0+cu126",
                        "Device or PyTorch pin")
            require(read(path/"exit.json")["code"]==0 and read(path/"exit.json")["state"]=="RETURNED","Worker exit")
            traces=[json.loads(x) for x in (path/"screen.jsonl").read_text().splitlines()]
            results=read(path/"results.json")
            require(len(results)==4,"Call slots")
            cell=[]
            for i,r in enumerate(results):
                row=dict(stage=stage,method=label,batch=path.name,call=i,warmup=i==0,
                         outcome=r["status"],mode=env["mode"])
                if "metrics" not in r:
                    rows.append(row);continue
                with np.load(path/f"call-{i}.npz",allow_pickle=False) as pair: e,v=pair["values"],pair["vectors"]
                require(e.shape==ref.shape and v.shape==basis.shape and e.dtype==v.dtype==np.float64,"Export shape/dtype")
                order=np.argsort(e)[::-1] if m["largest"] else np.argsort(e)
                e,v=e[order],v[:,order]
                residual=np.linalg.norm(a@v-v*e,axis=0)
                rank=np.linalg.matrix_rank(v)==m["k"]
                computed=dict(residual=float(residual.max()),eigenvalue=float(max(abs(e-ref))),
                     orthogonality=float(np.linalg.norm(v.T@v-np.eye(len(e)),"fro")),
                     backward=float(max(residual/((m["norm"]+abs(e))*np.linalg.norm(v,axis=0)))),
                     subspace=float(max(np.sin(subspace_angles(v,basis)))) if rank else None)
                archived=r["metrics"]
                key={"residual":"maximum_absolute_residual","eigenvalue":"maximum_absolute_eigenvalue_error",
                     "orthogonality":"orthogonality_error_frobenius","subspace":"subspace_sine"}
                for k,x in computed.items():
                    y=max(archived["backward_errors"]) if k=="backward" else archived[key[k]]
                    if x is None: require(y is None,"Rank metric")
                    else: np.testing.assert_allclose(x,y,rtol=1e-7,atol=2e-14)
                good=rank and computed["residual"]<=1e-7 and computed["eigenvalue"]<=1e-5 and computed["orthogonality"]<=1e-8
                require(r["status"]==("NONCONVERGED" if r["native"]<m["k"] else "VALID" if good else "INVALID"),"Gate drift")
                require(0<r["solver_seconds"]<=r["total_seconds"] and
                        r["valid_seconds"]==(r["total_seconds"]+r["validation_seconds"] if r["status"]=="VALID" else None),"Timing receipt")
                t=traces[i]
                require(t["index"]==i+1 and t["backend"]=="ieee" and t["mode"]==env["mode"] and
                        t.get("switch",0)+t.get("steps64",r["iterations"])==r["iterations"],"Trace receipt")
                row.update(computed,**{k:r[k] for k in (*CLOCKS,"iterations","native","peak_allocated","peak_reserved")},
                           switch=t.get("switch",0),finish=t.get("steps64",r["iterations"]),
                           trigger=t.get("reason"),repair_s=t.get("repair_s"),
                           mixed_s=t.get("mixed_s"),high_s=t.get("high_s"),checks=len(t["history"]),
                           export_sha256=digest(path/f"call-{i}.npz"))
                for f in t.get("forecasts",[]):
                    at_switch=f["step"]==row["switch"]
                    forecasts.append(dict(stage=stage,method=label,call=i,warmup=i==0,**f,observed_at_switch=row["finish"] if at_switch else None,
                                          error=f["fp64_now"]-row["finish"] if at_switch else None))
                rows.append(row)
                if i: cell.append(row)
            item=dict(stage=stage,method=label,valid=sum(r["outcome"]=="VALID" for r in cell),measured=3)
            for k in (*CLOCKS,*METRICS,"iterations","switch","finish","repair_s","mixed_s","high_s","checks","peak_allocated","peak_reserved"):
                vals=[r[k] for r in cell if r.get(k) is not None]
                item[k]=median(vals) if vals else None
                if k in CLOCKS and vals: item[k+"_iqr"]=float(np.diff(np.quantile(vals,[.25,.75]))[0])
            summary.append(item)
    for s in summary:
        base=next(r for r in summary if r["stage"]==s["stage"] and r["method"]=="M0")
        for k in CLOCKS:
            s[k+"_speedup"]=base[k]/s[k] if base[k] and s[k] and (k!="valid_seconds" or s["valid"]==3==base["valid"]) else None
    out.mkdir()
    for name,records in (("calls",rows),("summary",summary),("forecasts",forecasts)): table(out/(name+".csv"),records)
    save(out/"provenance.json",dict(cost_sha256=digest(costs),archive=pins,limits=[1e-7,1e-5,1e-8]))
    return summary

