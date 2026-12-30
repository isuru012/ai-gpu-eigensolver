"""Independent final audit and sanitized Stage N receipts. No live providers."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np
from scipy.sparse import coo_matrix
from stage_k.common import digest, inventory, read, require, save
from stage_l.run import LIMITS
from stage_l_ablation.cloud_audit import write_csv
from stage_m.audit import recompute
from stage_j_execution.live import canary_receipt
from stage_n import controller, design as d, live

DESIGN="040dcb87f4689d4b823abf7726591e5f20458b34005d3eb6e8fc715089d0215e"


class Audit(live.Session):
    def __init__(self,root):
        super().__init__(root,live.spec(root))
        self.calls=[]
        self.cache={}
        self.fixtures={}
        self.export_count=0

    def validate(self,folder,fixture,label,fit,prior=None):
        require(prior is not None,"Replay requires recorded original clocks")
        job=read(folder/"reservation.json")
        returned=super().validate(folder,fixture,label,fit,prior)
        if fixture not in self.cache:
            meta=read(fixture/"meta.json")
            with np.load(fixture/"a.npz",allow_pickle=False) as f:
                a=coo_matrix((f["data"],f["indices"]),shape=(meta["n"],)*2).tocsr() if meta["sparse"] else f["matrix"]
            with np.load(fixture/"reference.npz",allow_pickle=False) as f:
                ev,v=f["values"],f["vectors"]
            require(np.linalg.norm(a@v-v*ev,axis=0).max()<=1e-9,"Reference residual")
            self.fixtures[fixture.name]=dict(fixture=fixture.name,split=job["split"],family=meta["family"],
                n=meta["n"],seed=meta["seed"],start_seed=meta["start_seed"],gap=meta["gap"],
                sha256=job["fixture_pin"])
            self.cache[fixture]=meta,a,ev,v
        meta,a,ev,v=self.cache[fixture]
        exports={p.name for p in folder.glob("call-*.npz")}
        require(exports=={f"call-{r['call']}.npz" for r in returned if r["execution"]=="RETURNED"},"Export coverage")
        for r in returned:
            if r["execution"]!="RETURNED":
                continue
            actual=recompute(a,ev,v,meta,folder/f"call-{r['call']}.npz")
            fields=dict(residual=actual["maximum_absolute_residual"],
                eigenvalue=actual["maximum_absolute_eigenvalue_error"],
                orthogonality=actual["orthogonality_error_frobenius"],
                backward=max(actual["backward_errors"]),subspace=actual["subspace_sine"])
            for field,value in fields.items():
                np.testing.assert_allclose(value,r[field],rtol=1e-7,atol=2e-14)
            independent=(r["native_count"]>=8 and actual["subspace_sine"] is not None
                         and all(actual[k]<=v for k,v in LIMITS.items()))
            require(independent==r["valid"],"Independent gate mismatch")
            self.export_count+=1
        return returned

    def open_holdout(self,freeze):
        require((self.root/"holdout").is_dir(),"Audit cannot materialize holdout")
        super().open_holdout(freeze)
        observed={}
        with tarfile.open(self.root/"holdout.tar") as tf:
            for m in tf:
                if not m.isfile():
                    require(m.isdir(),"Unsafe holdout member")
                    continue
                require(m.name.startswith("holdout/") and ".." not in Path(m.name).parts
                        and m.name not in observed,"Invalid holdout member")
                with tf.extractfile(m) as f:
                    h=hashlib.sha256()
                    for block in iter(lambda:f.read(1024*1024),b""):
                        h.update(block)
                observed[m.name.removeprefix("holdout/")]=h.hexdigest()
        require(observed==inventory(self.root/"holdout"),"Holdout extraction differs from sealed bytes")


def proposals(root):
    out=[]
    seen=set()
    for job in d.schedule():
        name=f"b{job['block']}-r{job['round']}-{job['arm']}"
        path=root/"slots"/name
        r=read(path/"result.json")
        reserved=read(path/"reservation.json")
        a=r["inference"]
        if job["arm"]!="deterministic":
            inbox=root/"proposals"/name
            seen.add(name)
            req=read(inbox/"request.json")
            cal=req["calibration"]
            expected=[dict(id=x[0],family=x[1],dimension=math.prod(x[2])) for x in d.DEV[job["block"]-1]]
            guide={"M0":"FP64","F8/F17/F25":"fixed warm switch","K":"frozen adaptive K",
                   "R":"frozen workload routing",
                   "M-cadence-margin":"workload routing plus FP64 checkpoint cadence and cost margin percent"}
            require(cal["policy_guide"]==guide,"Public prompt text changed")
            if job["round"]>1:
                previous=[root/"slots"/f"b{job['block']}-r{job['round']-1}-{arm}"/"manifest.json"
                          for arm in d.ARMS]
                require(max(p.stat().st_mtime for p in previous)<=(inbox/"request.json").stat().st_mtime,
                        "Proposal request precedes prior round close")
            require(set(req)=={"menu","calibration","history","canary"} and
                    set(cal)=={"workloads","frozen_costs","initial_controls","policy_guide","round","slots"}
                    and req["menu"]==[{"id":p} for p in d.MENU]
                    and req["history"]==reserved["history"] and req["canary"] is False
                    and cal["workloads"]==expected and cal["frozen_costs"]==read(root/"K-local.json")
                    and cal["initial_controls"]==reserved["initial"] and cal["round"]==job["round"]
                    and cal["slots"]==8,"Delivered prompt diverges from reconstructed reservation")
            for item in (*req["history"],*cal["initial_controls"]):
                for row in item["calls"]:
                    plain={"workload","call","execution","solver_seconds","total_seconds"}
                    allow_num=item in req["history"] and job["arm"]=="correctness_aware"
                    require(set(row)==(plain|{"numerical"} if allow_num else plain) and row["call"] in (1,2),
                            "Unexpected delivered feedback field")
            require(a["evidence"]==digest(inbox/"manifest.json")
                    and read(inbox/"manifest.json")==inventory(inbox,("manifest.json",)),"Proposal manifest")
            tr=read(inbox/"transport.json")
            require(tr["account"]==("LobAgentA" if job["arm"]=="runtime_only" else "LobAgentB"),"Agent account receipt")
            if a["status"]=="RECEIVED":
                require(canary_receipt(inbox,tr["account"])==a["raw"],"Trusted proposal mismatch")
            usage=None
            if (inbox/"events.jsonl").exists():
                for line in (inbox/"events.jsonl").read_text(encoding="utf8").splitlines():
                    try:
                        e=json.loads(line)
                    except ValueError:
                        continue
                    if e.get("type")=="turn.completed" and isinstance(e.get("usage"),dict):
                        usage={k:v for k,v in e["usage"].items()
                               if k in ("input_tokens","cached_input_tokens","output_tokens") and type(v) is int}
            require(usage==a["usage"],"Token usage mismatch")
        out.append(dict(**job,policy=r["policy"],status=r["status"],
            gpu_slots=sum(map(len,r["evaluations"].values())),seconds=a["seconds"],expenditure=a.get("expenditure"),
            **(a["usage"] or {})))
    require(seen=={x.name for x in (root/"proposals").iterdir()},"Proposal inbox coverage")
    return out


def audit(root,out):
    require(digest(root/"design.json")==DESIGN and all((root/x).exists() for x in
           (".lock","registration.json","summary.json","nominations.json","holdout","batches","slots")),
            "Expected completed Stage N evidence")
    ctx=Audit(root)
    summary=controller.execute(ctx,verify=True)
    require((summary["closed_slots"],summary["closed_batches"],summary["reserved_gpu_slots"])==(72,190,570),
            "Final budget mismatch")
    pp=proposals(root)
    rows,batches=[],[]
    freeze_time=(root/"nominations.json").stat().st_mtime
    slot_times=[(p/"manifest.json").stat().st_mtime for p in (root/"slots").iterdir()]
    require(max(slot_times)<=freeze_time,"Nomination precedes a slot seal")
    anomalies=[]
    for path in sorted((root/"batches").iterdir()):
        job=read(path/"reservation.json")
        rec=read(path/"result.json")
        if job["split"]=="holdout":
            require((path/"reservation.json").stat().st_mtime>=freeze_time,"Holdout reservation precedes freeze")
        receipt=read(path/"exit.json") if (path/"exit.json").exists() else {}
        if rec["state"]=="UNSCORED_INTERRUPTED":
            anomalies.append(path.name)
            require(not receipt and not list(path.glob("*.npz")) and all(r["execution"]=="INTERRUPTED"
                    and not r["valid"] for r in rec["rows"]),"Unscored disposition")
        entry=dict(batch=path.name,split=job["split"],fixture=job["fixture"],policy=job["policy"],
                   state=rec["state"],sha256=digest(path/"manifest.json"),
                   dispatch_wall_seconds=receipt.get("wall_seconds"),protected_worker_seconds=receipt.get("seconds"))
        batches.append(entry)
        for r in rec["rows"]:
            rows.append(dict(batch=path.name,split=job["split"],fixture=job["fixture"],policy=job["policy"],
                warmup=r["call"]==0,**{k:v for k,v in r.items() if k not in ("fp64_history","forecasts","margin","gates")}))
    require(anomalies==["final-n-test-t1-control-K"] and ctx.export_count==567,"Export or interruption coverage")
    pairs=[]
    for block in (1,2,3):
        for recipe in d.HOLDOUT:
            case=recipe[0]
            specs=[read(root/"batches"/f"final-{case}-b{block}-{arm}"/"reservation.json")
                   for arm in ("runtime_only","correctness_aware")]
            pairs.append(dict(block=block,fixture=case,policy=specs[0]["policy"],
                same_payload=specs[0]["solver"]==specs[1]["solver"],
                solver_sha256=specs[0]["solver"]))
    require(all(r["same_payload"] for r in pairs),"Stage N AI nominee payloads differ")
    out.mkdir()
    write_csv(out/"ai-payload-pairs.csv",pairs)
    for name,data in (("calls",rows),("proposals",pp),("batches",batches),("fixtures",list(ctx.fixtures.values()))):
        write_csv(out/f"{name}.csv",data)
    save(out/"provenance.json",dict(design_sha256=DESIGN,holdout_sha256=ctx.spec["commitment"],
        registration_sha256=digest(root/"registration.json"),freeze_sha256=digest(root/"nominations.json"),
        summary_sha256=digest(root/"summary.json"),runtime=live.j.h.PIN,nominees=summary["nominations"],
        proposal_counts=Counter(x["status"] for x in pp),execution_counts=Counter(x["execution"] for x in rows),
        eigenpairs_revalidated=ctx.export_count,slot_manifests={p.name:digest(p/"manifest.json") for p in
        sorted((root/"slots").iterdir())},unscored=anomalies))
    print(f"{ctx.export_count} exports independently verified. {len(pp)} slots, {len(batches)} batches.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("root","out"):
        p.add_argument(field,type=lambda s:Path(s).resolve())
    audit(**vars(p.parse_args()))


