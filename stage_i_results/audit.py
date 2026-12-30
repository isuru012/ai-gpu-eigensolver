"""Read-only Stage I audit. Derive tables without opening the campaign for writes."""
import csv
from pathlib import Path

import numpy as np
from phase3_calibrate import broker as b
from phase3_profile.trace import lines
from stage_h_results.audit import independent
from phase3_transfer import broker as h

OUT=Path(__file__).parent
PIN="cd4d18baec923bbe05a3c09b114e0bb906c9c05d98d4f98c7334e898b71e85bd"


def write(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    reg,pin=b.active_registration()
    h.require(h.digest(pin)==h.digest(b.ROOT/"registration.json")==PIN,"Stage I pin")
    h.require(b.sealed_prefix(b.ROOT,reg["jobs"])==8,"Incomplete Stage I batches")
    calls, ops, snapshots, memory = [],[],[],[]
    for i,job in enumerate(reg["jobs"]):
        folder=b.ROOT/f"batch-{i:03}"
        data=h.PREP/job["case"]
        reservation=dict(batch=job,inputs=reg["inputs"],registration=PIN)
        result=independent(folder,job,data,h.replay(folder,reservation,data,reg))
        b.check_calibration(folder,job)
        traces=lines(folder/"screen.jsonl")
        doc=h.read(folder/"calibration.json")
        for row,t in zip(result["rows"],traces):
            if job["mode"]=="F25":
                h.require(t["products32"]==2*t["switch"]+1 and not t["history"] and
                          (t["reason"]=="fixed") == (t["switch"]==25),"F25 trace mismatch")
            calls.append(dict(batch=i,**job,**row,kind="diagnostic" if row["warmup"] else "scored",
                              mixed_s=t.get("mixed_s",0),repair_s=t.get("repair_s",0),
                              finish_s=t["high_s"] if "high_s" in t else t["stages"][0]["seconds"],
                              export_sha256=h.digest(folder/(row["id"]+".npz")),
                              manifest_sha256=h.digest(folder/"manifest.json")))
        for point in doc["trace"]:
            for j,(ritz,working,accurate) in enumerate(zip(point["ritz"],point["working"],point["accurate"])):
                snapshots.append(dict(**job,step=point["step"],column=j,native=point["native"],ritz=ritz,
                                      working=working,accurate=accurate))
        micro=doc["microbench"]
        if micro:
            memory.append(dict(**job,**{k:v for k,v in micro.items() if k!="rows"},
                               duplicate_bytes=micro["allocated_with_low"]-micro["allocated_before"]))
            for row in micro["rows"]:
                for index,sample in enumerate(row["samples"]):
                    ops.append(dict(**job,operation=row["operation"],width=row["width"],sample=index,**sample))
    h.require(len(calls)==32 and sum(r["warmup"] for r in calls)==8,"Call accounting")
    for name,rows in (("calls.csv",calls),("operations.csv",ops),("snapshots.csv",snapshots),("memory.csv",memory)):
        write(name,rows)
    print("Manifests 8, exports 32, valid",sum(row["valid"] for row in calls),"diagnostic samples",len(ops))
    for metric in ("residual","eigenvalue","orthogonality","backward","subspace"):
        print(metric,max(row[metric] for row in calls))


if __name__=="__main__":
    audit()
