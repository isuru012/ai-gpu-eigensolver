"""Offline only. Read the original qualification without touching its lock."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import subspace_angles
from phase3_mixed_precision.run import BASE, PIN, read, digest, identity, existing, inspect_record
from phase3_mixed_precision.study import fixture, VENDOR

ROOT=BASE/"qualification"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def audit():
    reg=read(ROOT/"registration.json")
    check(reg==identity("qualification"),"Registration drift")
    print(digest(ROOT/"registration.json"),reg["staged"],len(reg["validators"]))
    version=read(VENDOR/"source.json")
    rows=[]
    check(len(list(ROOT.glob("batch-*")))==8,"Unexpected batch count")
    for i,b in enumerate(reg["schedule"]):
        folder=ROOT/f"batch-{i:03}"
        record=existing(folder,b)
        inspect_record(folder,record)
        n,m=b["n"],b["mode"]
        env=read(folder/"environment.json")
        runtime=read(folder/"integrity.json")
        check(runtime==dict(runtime_before=PIN,runtime_after=PIN,validator_sha256=reg["validators"]),"Runtime")
        check(env["worker_account"].lower().endswith("\\lobworker") and env["device"]=="cuda:0"
              and env["gpu"]=="NVIDIA GeForce RTX 3060 Ti" and env["torch"]==version["version"]
              and env["torch_git"]==version["revision"] and env["cuda_build"]=="12.6","Worker identity")
        task=read(folder/"worker.json")
        check(task["device"]=="cuda" and task["torch"]==env["torch"] and task["revision"]==env["torch_git"]
              and len(task["jobs"])==2,"Worker specification")
        traces=list(map(json.loads,(folder/"precision.jsonl").read_text().splitlines()))
        raw=list(map(json.loads,(folder/"worker-rows.jsonl").read_text().splitlines()))
        check(len(raw)==2 and not (folder/"stderr.txt").read_bytes(),"Logs")
        a,x,d,u=fixture(n,[.1,.1],171)
        check(np.allclose(np.linalg.eigvalsh(a),d,rtol=0,atol=1e-12),"Spectrum")
        for j,(r,t) in enumerate(zip(record["rows"],traces)):
            key=f"call-{j}"
            check(task["jobs"][j]==dict(id=key,input="a.npz",initial="x.npy",n=n,k=8,block=13,
                      cap=900,tol=5e-9,sparse=False,largest=False,gpu_bytes=2**30),"Job")
            check(r["id"]==key and r["warmup"]==(j==0) and all(r[k]==v for k,v in raw[j].items()),"Raw row")
            check(t["backend"]=="ieee" and r["total_seconds"]>=r["solver_seconds"]>0,"Timing")
            s=t["stages"]
            if m in ("M2","M3"):
                check(s[0]["products32"]==2*s[0]["steps"]+1,"Product count")
            if m=="M3":
                h=t["history"]
                check([p[0] for p in h]==list(range(1,s[0]["steps"]+1)) and
                      [p[0] for p in h if p[2]>=p[1]]==[len(h)] and t["recovery"]=="residual_gap","Trigger")
            with np.load(folder/(key+".npz"),allow_pickle=False) as f:
                e,v=f["values"].astype(float),f["vectors"].astype(float)
                check(f["values"].dtype==f["vectors"].dtype==(np.float32 if m=="M1" else np.float64),"dtype")
            norms=np.array([np.linalg.norm(a@z-l*z) for z,l in zip(v.T,e)])
            metrics=dict(residual=max(norms),backward=max(norms/((2+abs(e))*np.linalg.norm(v,axis=0))),
                eigenvalue=max(abs(sorted(e)-d[:8])),orthogonality=np.linalg.norm(v.T@v-np.eye(8)),
                subspace=max(np.sin(subspace_angles(u,v))))
            for k,val in metrics.items():
                check(np.isclose(val,r[k],atol=3e-15,rtol=1e-7),k)
            ok=(r["native_count"]>=8 and metrics["residual"]<=1e-7 and
                metrics["eigenvalue"]<=1e-5 and metrics["orthogonality"]<=1e-8)
            check(r["valid"]==ok and r["valid_seconds"]==(r["total_seconds"]+r["validation_seconds"] if ok else None),"Decision")
            row=dict(batch=i,n=n,mode=m,**r,first=s[0]["steps"],last=s[-1]["steps"] if len(s)>1 else 0,
                     first_ms=s[0]["seconds"]*1000,last_ms=s[1]["seconds"]*1000 if len(s)>1 else 0,
                     restart_ms=t.get("restart_seconds",0)*1000,products32=s[0]["products32"],
                     export=digest(folder/(key+".npz")),manifest=digest(folder/"manifest.json"))
            perturb=(a.astype(np.float32).astype(float)-a)@v
            row["storage_effect"]=float(np.linalg.norm(perturb,axis=0).max())
            row["rounded_operator_residual"]=float(np.linalg.norm(a@v+perturb-v*e,axis=0).max())
            rq=np.sum(v*(a@v),axis=0)/np.sum(v*v,axis=0)
            row["rq_residual"]=float(np.linalg.norm(a@v-v*rq,axis=0).max())
            row["rq_eigen_error"]=float(abs(np.sort(rq)-d[:8]).max())
            row["norm_defect"]=float(abs(np.sum(v*v,axis=0)-1).max())
            rows.append(row)
            if j:
                print(n,m,*[f"{float(row[k] or 0):.6g}" for k in ("first","last","native_count","solver_seconds","total_seconds","valid_seconds","residual","backward","eigenvalue","orthogonality","subspace","first_ms","restart_ms","last_ms")],r["warnings"])
                if m=="M3": print(h[-2:])
    print("valid",sum(r["valid"] for r in rows),"warnings",sum(len(r["warnings"]) for r in rows))
    print("same exports",sum(rows[j]["export"]==rows[j+1]["export"] for j in range(0,16,2)))
    return rows


if __name__=="__main__":
    results=audit()
    with Path(__file__).with_name("qualification.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
