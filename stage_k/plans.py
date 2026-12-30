"""Plan generation, development-only hardware calibration and incremental CSV."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from stage_k.common import read,save,require,digest
from stage_k.run import replay


def fit(root):
    batches={}
    for path in sorted(root.glob("batch-*")):
        replay(path)
        job=read(path/"reservation.json")
        require(job.get("split")=="development","Refuse calibration from holdout")
        batches[job["method"]]=path
    low,high=(batches[x] for x in ("F17","M0"))
    records=lambda p:read(p/"results.json")[1:]
    require(all(r["status"]=="VALID" for p in (low,high) for r in records(p)),"Calibration needs valid batches")
    trace=lambda p:[json.loads(x) for x in (p/"screen.jsonl").read_text().splitlines()][1:]
    a,b=trace(high),trace(low)
    cast=read(low/"probe.json")
    rates=[]
    for t in a:
        r=[max(x) for x in t["working_norms"]]
        if len(r)>6 and 0<r[-1]<r[4]: rates.append((r[-1]/r[4])**(1/(len(r)-5)))
    require(rates,"Unresolved FP64 progress prior")
    mixed=median((t["mixed_s"]-cast["cast"])/t["switch"] for t in b)
    require(mixed>0,"Mixed cost not resolved")
    return dict(**cast,repair=median(t["repair_s"] for t in b),mixed=mixed,rho=median(rates),
                fp64=median(r["solver_seconds"]/r["iterations"] for r in records(high)),
                baseline=median(r["iterations"] for r in records(high)),
                finish17=median(t["steps64"] for t in b))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    sub=cli.add_subparsers(dest="command",required=True)
    p=sub.add_parser("plan");p.add_argument("output",type=Path);p.add_argument("fixtures",nargs="+")
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--cost",type=Path)
    p.add_argument("--bundle",type=Path)
    p=sub.add_parser("fit");p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    p=sub.add_parser("export");p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    x=cli.parse_args()
    if x.command=="fit": save(x.output,fit(x.root))
    elif x.command=="plan":
        require(not x.calibrate or len(x.fixtures)==1,"Use a single development fixture per calibration cell")
        bundle=read(x.bundle) if x.bundle else None
        methods=["M0","F17"] if x.calibrate else ["M0","F17","F25","size"]
        if x.cost: methods+=["K"]
        if bundle: methods+=["J:"+key for key in bundle["nominations"]]
        save(x.output,[dict(fixture=f,method=m,split="development" if x.calibrate else "evaluation",
                         probe=x.calibrate and m=="F17",cost=read(x.cost) if m=="K" else None,
                         bundle=bundle if m.startswith("J:") else None,
                         source_pin=digest(x.cost) if m=="K" else digest(x.bundle) if m.startswith("J:") else None)
                         for f in x.fixtures for m in methods])
    else:
        with x.output.open("x",newline="",encoding="utf8") as f:
            writer=csv.writer(f)
            writer.writerow(("batch","fixture","method","call","warmup","outcome","solver_s","upload_return_s",
                             "valid_s","iterations","absolute_residual","backward_error","subspace_sine"))
            for b in sorted(x.root.glob("batch-*")):
                if not (b/"manifest.json").exists(): continue
                replay(b)
                j=read(b/"reservation.json")
                for r in read(b/"results.json"):
                    m=r.get("metrics",{})
                    writer.writerow((b.name,j["fixture"],j["method"],*(r.get(k) for k in
                           ("call","warmup","status","solver_seconds","total_seconds","valid_seconds","iterations")),
                           m.get("maximum_absolute_residual"),max((v for v in m.get("backward_errors",[]) if v is not None),default=None),
                           m.get("subspace_sine")))
