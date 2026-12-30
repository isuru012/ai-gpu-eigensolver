"""Read-only independent Stage M audit and compact publication export."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
from scipy.linalg import subspace_angles
from scipy.sparse import coo_matrix

from stage_k.common import digest, inventory, read, require, save
from stage_l.run import LIMITS, estimate, operator
from stage_l_ablation.cloud_audit import write_csv
from stage_m import run
from stage_m.policy import payload

DESIGN = "0a72b8a46878b8cda837c08e60b25fc9d80260676e338322c3aab0f71e056880"


def archive_members(root, design):
    archive = root/"holdout.tar"
    require(digest(archive)==design["holdout_archive"], "Sealed archive digest")
    observed = {}
    with tarfile.open(archive) as stream:
        for item in stream:
            p=PurePosixPath(item.name)
            require(p.parts and p.parts[0]=="holdout" and ".." not in p.parts
                    and (item.isfile() or item.isdir()), "Unexpected holdout member")
            if item.isfile():
                name=p.relative_to("holdout").as_posix()
                require(name not in observed,"Duplicate holdout file")
                with stream.extractfile(item) as data:
                    observed[name]=hashlib.file_digest(data,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_digest(data)
    require(observed == inventory(root/"holdout"),"Opened holdout differs from sealed archive")


def stream_digest(data):
    h=hashlib.sha256()
    for block in iter(lambda: data.read(1024*1024),b""):
        h.update(block)
    return h.hexdigest()


def operator_and_reference(folder, meta):
    a=operator(folder,meta)
    if meta["sparse"]:
        a=coo_matrix((a[1],a[0]),shape=(meta["n"],meta["n"])).tocsr()
        require((a-a.T).nnz==0 and a.nnz==meta["nnz"],"Sparse shape or symmetry")
    with np.load(folder/"reference.npz",allow_pickle=False) as ref:
        ev,v=ref["values"],ref["vectors"]
    require(np.linalg.norm(a@v-v*ev,axis=0).max() <= 1e-9
            and np.linalg.norm(v.T@v-np.eye(8),"fro")<=1e-10
            and meta["gap"]>1e-10,"Reference accuracy and boundary")
    return a,ev,v


def recompute(a,target,basis,meta,export):
    with np.load(export,allow_pickle=False) as data:
        ev,v=data["values"],data["vectors"]
    require(ev.shape==(8,) and v.shape==basis.shape and ev.dtype==v.dtype==np.float64
            and np.isfinite(ev).all() and np.isfinite(v).all(),"Malformed FP64 eigenpairs")
    order=np.argsort(ev)
    ev,v=ev[order],v[:,order]
    res=np.linalg.norm(a@v-v*ev,axis=0)
    ee=np.abs(ev-target)
    return dict(residuals=res, eigenvalue_errors=ee, maximum_absolute_residual=float(max(res)),
        maximum_absolute_eigenvalue_error=float(max(ee)),
        orthogonality_error_frobenius=float(np.linalg.norm(v.T@v-np.eye(8),"fro")),
        backward_errors=res/((meta["norm"]+np.abs(ev))*np.linalg.norm(v,axis=0)),
        subspace_sine=float(max(np.sin(subspace_angles(basis,v)))) if np.linalg.matrix_rank(v)==8 else None)


def derive_fit(dev):
    by_family=defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in dev:
        if not r["warmup"]:
            by_family[r["family"]][r["fixture"]][r["label"]].append(r)
    result={}
    for family,cells in by_family.items():
        enters=[]
        for cell in cells.values():
            a,b=cell["M0"],cell["F17"]
            valid=len(a)==len(b)==2 and all(r["status"]=="VALID" for r in a+b)
            enters.append(valid and {r["switch"] for r in b}=={17}
                          and max(r["valid_seconds"] for r in b)<min(r["valid_seconds"] for r in a))
        result[family]=dict(enter_mixed=all(enters),
            baseline=max(r["iterations"] for c in cells.values() for r in c["M0"]),
            finish17=max(r["finish"] for c in cells.values() for r in c["F17"]))
    return result


def audit(root,out):
    design_hash=digest(root/"design.json")
    require(design_hash==DESIGN,"Unexpected Stage M design")
    design=run.check(root)
    require(read(root/"registration.json")==dict(design=design_hash,absolute_path=str(root)),
            "Execution registration mismatch")
    archive_members(root,design)
    require(LIMITS==dict(maximum_absolute_residual=1e-7,maximum_absolute_eigenvalue_error=1e-5,
                         orthogonality_error_frobenius=1e-8),"Numerical gates changed")
    freeze=root/"frozen-policy.json"
    frozen=read(freeze)
    freeze_time=freeze.stat().st_mtime
    cost=read(root/"K-local.json")
    calls,forecasts,checks=[],[],[]
    manifests={}
    fixtures_summary=[]
    for split in ("development","holdout"):
        plan=design["plans"][split]
        batches=sorted((root/f"runs-{split}").glob("batch-*"))
        require([p.name for p in batches]==[f"batch-{i:03}" for i in range(len(plan))],"Batch coverage")
        fitted={}
        if split=="holdout":
            fitted=derive_fit(calls)
            require(frozen==dict(design=design_hash,fit=fitted,development=manifests["development"]),
                    "Development-only freeze mismatch")
        manifests[split]={}
        last=None
        for spec,b in zip(plan,batches):
            f=root/split/spec["name"]
            qualification=f/"manifest.json"
            if f!=last:
                require(digest(qualification)==design[split][f.name]
                        and read(qualification)==inventory(f,("manifest.json",)),"Fixture identity")
                meta=read(f/"meta.json")
                require(meta["tol"]==5e-9 and meta["k"]==8 and meta["block"]==13 and not meta["largest"],"Input settings")
                a,target,basis=operator_and_reference(f,meta)
                fixtures_summary.append(dict(fixture=f.name,split=split,sha256=digest(qualification),
                    **{k:meta[k] for k in ("family","n","nnz","seed","start_seed","norm","gap")}))
                last=f
            job=dict(**spec,fixture=str(f),fixture_pin=design[split][f.name],cost=cost,fit=fitted)
            require(read(b/"reservation.json")==job,"Reserved job mismatch")
            manifest=b/"manifest.json"
            require(read(manifest)==inventory(b,("manifest.json",)),"Batch ledger mismatch")
            manifests[split][b.name]=digest(manifest)
            process=read(b/"process.json")
            require(process["pid"]>0 and
                    (split=="development" and process["started"]<=freeze_time and manifest.stat().st_mtime<=freeze_time
                     or split=="holdout" and process["started"]>=freeze_time),"Observed freeze order mismatch")
            exit_receipt=read(b/"exit.json")
            env=read(b/"environment.json")
            eligible=env["free"]>=estimate(meta,True)
            mode,code=payload(spec["label"],meta,eligible,cost,fitted)
            require(env["eligible"]==eligible and env["mode"]==mode
                    and env["gpu"]=="NVIDIA GeForce RTX 3060 Ti" and env["torch"]=="2.11.0+cu126"
                    and env["revision"]=="70d99e998b4955e0049d13a98d77ae1b14db1f45"
                    and env["solver_sha256"]==digest(b/"solver.py") and (b/"solver.py").read_bytes()==code,
                    "Execution or solver identity mismatch")
            rows=read(b/"results.json")
            traces=[json.loads(line) for line in (b/"screen.jsonl").read_text().splitlines()]
            require(len(rows)==len(traces)==3 and exit_receipt=={"state":"RETURNED","code":0},"Nonterminal batch")
            for i,(r,t) in enumerate(zip(rows,traces)):
                raw=read(b/f"call-{i}.json")
                require(raw["call"]==i and raw["warmup"]==(i==0) and all(r[k]==v for k,v in raw.items())
                        and 0<raw["solver_seconds"]<=raw["total_seconds"] and r["validation_seconds"]>=0
                        and raw["peak_allocated"]<=raw["peak_reserved"]<=env["capacity"],"Timing or memory receipt")
                actual=recompute(a,target,basis,meta,b/f"call-{i}.npz")
                for key,value in actual.items():
                    if value is None:
                        require(r["metrics"][key] is None,"Missing subspace diagnostic")
                    else:
                        np.testing.assert_allclose(value,r["metrics"][key],rtol=1e-7,atol=2e-14)
                valid=all(actual[k]<=v for k,v in LIMITS.items()) and actual["subspace_sine"] is not None
                status="NONCONVERGED" if raw["native"]<8 else "VALID" if valid else "INVALID"
                require(r["status"]==status and
                        r["valid_seconds"]==(r["total_seconds"]+r["validation_seconds"] if status=="VALID" else None)
                        and r["execution"]==exit_receipt["state"],"Acceptance drift")
                switch=t.get("switch") or 0
                finish=t.get("steps64",raw["iterations"])
                hist=t.get("history",[])
                fc=t.get("forecasts",[])
                err=next((p["fp64_now"]-finish for p in fc if p["step"]==switch),None)
                require(t["index"]==i+1 and t["backend"]=="ieee" and t["mode"]==mode==r["mode"]
                        and switch+finish==raw["iterations"] and (switch,finish,len(hist),err)==
                        (r["switch"],r["finish"],r["checks"],r["forecast_error_at_switch"])
                        and t.get("reason")==r["trigger"] and fc==r["forecasts"],"Precision trace mismatch")
                ident=dict(split=split,batch=b.name,fixture=f.name,family=meta["family"],label=spec["label"])
                calls.append(dict(**ident,**raw,status=status,mode=mode,switch=switch,finish=finish,
                    validation_seconds=r["validation_seconds"],valid_seconds=r["valid_seconds"],
                    checks=len(hist),trigger=r["trigger"],forecast_error=err,
                    mixed_s=t.get("mixed_s"),repair_s=t.get("repair_s"),high_s=t.get("high_s"),
                    products32=t.get("products32",0),solver_sha256=env["solver_sha256"],
                    max_backward=max(actual.pop("backward_errors")),
                    **{k:v for k,v in actual.items() if k not in ("residuals","eigenvalue_errors")}))
                for p in fc:
                    forecasts.append(dict(**ident,call=i,warmup=i==0,**p,
                        observed_finishing=finish if p["step"]==switch else None,
                        signed_error=p["fp64_now"]-finish if p["step"]==switch else None))
                for step,high,gap in hist:
                    checks.append(dict(**ident,call=i,warmup=i==0,step=step,
                        **{f"fp64_residual_{k+1}":v for k,v in enumerate(high)},
                        **{f"discrepancy_{k+1}":v for k,v in enumerate(gap)}))
    require(len(calls)==96 and len(fixtures_summary)==8,"Audit coverage")
    out.mkdir()
    for name,data in (("calls",calls),("forecasts",forecasts),("fp64-checkpoints",checks),("fixtures",fixtures_summary)):
        write_csv(out/f"{name}.csv",data)
    save(out/"provenance.json",dict(design_sha256=design_hash,archive_sha256=design["holdout_archive"],
        freeze_sha256=digest(freeze),registration_sha256=digest(root/"registration.json"),
        k_local_sha256=design["k_local"],sources=design["sources"], frozen_fit=frozen["fit"],
        manifests=manifests,counts=Counter(r["status"] for r in calls),
        phase_counts={s:Counter(r["status"] for r in calls if r["split"]==s) for s in ("development","holdout")}))
    print(Counter(r["status"] for r in calls))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("root","out"):
        p.add_argument(field,type=lambda s:Path(s).resolve())
    audit(**vars(p.parse_args()))
