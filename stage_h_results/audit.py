"""Revalidate the complete Stage H archive without GPU execution or ledger writes."""
from collections import defaultdict
import csv
from statistics import geometric_mean, median

import numpy as np
from scipy import sparse
from scipy.linalg import subspace_angles

from phase3_transfer import broker as h
from phase3_profile.trace import lines

OUT = h.Path(__file__).parent
CLOCKS = ("solver_seconds", "total_seconds", "valid_seconds")


def write(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def independent(folder, job, data, result):
    with np.load(data/"a.npz", allow_pickle=False) as src:
        n = job["n"]
        a = (sparse.coo_matrix((src["data"],src["indices"]),shape=(n,n)).tocsr()
             if job["sparse"] else src["matrix"])
    with np.load(data/"reference.npz", allow_pickle=False) as ref:
        expected,basis = ref["values"],ref["vectors"]
    norm = h.read(data/"meta.json")["norm"]
    for row in result["rows"]:
        with np.load(folder/(row["id"]+".npz"),allow_pickle=False) as file:
            e,x = file["values"],file["vectors"]
        r = np.linalg.norm(a@x-x*e,axis=0)
        ordered = np.sort(e)[::-1] if job["largest"] else np.sort(e)
        metrics = dict(residual=max(r), eigenvalue=max(abs(ordered-expected)),
                       orthogonality=np.linalg.norm(x.T@x-np.eye(len(e)),"fro"),
                       backward=max(r/((norm+abs(e))*np.linalg.norm(x,axis=0))),
                       subspace=max(np.sin(subspace_angles(basis,x))))
        for key,value in metrics.items():
            np.testing.assert_allclose(row[key],value,rtol=1e-7,atol=2e-14)
        expected_valid = (row["native_count"]>=8 and np.linalg.matrix_rank(x)==8
                          and all(metrics[k]<=limit for k,limit in
                                  zip(("residual","eigenvalue","orthogonality"),(1e-7,1e-5,1e-8))))
        h.require(row["valid"]==expected_valid,"Independent gate disagrees")
    return result


def audit():
    reg=h.continuation_registration()
    pin=h.HERE/"continuation.json"
    h.require(h.read(pin)==reg and h.digest(pin)==(h.HERE/"continuation.sha256").read_text().strip(),"Continuation")
    h.require_recovery(reg,pin)
    folders=sorted(h.ROOT.glob("batch-*"))
    h.require([p.name for p in folders]==[f"batch-{i:03}" for i in range(20)],"Incomplete schedule")
    records,calls=[],[]
    for i,(folder,job) in enumerate(zip(folders,reg["jobs"])):
        h.require(not h.reserve(folder),"Unsealed batch")
        data=h.PREP/job["case"]
        receipt=dict(batch=job,inputs=reg["inputs"],registration=h.digest(pin))
        record=independent(folder,job,data,h.replay(folder,receipt,data,reg))
        records.append(record)
        for row, trace in zip(record["rows"],lines(folder/"screen.jsonl")):
            switch=trace.get("switch",0)
            if job["mode"] in ("F17","F25"):
                h.require(switch<=int(job["mode"][1:]) and
                          (trace["reason"]=="fixed")== (switch==int(job["mode"][1:])), "Fixed-switch receipt")
            if job["mode"]=="M3d":
                h.require([p[0] for p in trace["history"]]==list(range(10,switch+1,10)), "Cadence")
                crossings=[j for j,r,d in trace["history"] if max(d)>=max(r)]
                h.require(crossings==([switch] if trace["reason"]=="gap" else []),"Residual crossing")
            calls.append(dict(batch=i,**job,**row,validation_origin="CPU recovery" if i==0 else "campaign",
                              mixed_seconds=trace.get("mixed_s",0),repair_seconds=trace.get("repair_s",0),
                              finish_seconds=trace.get("high_s",trace.get("stages",[{}])[0].get("seconds")),
                              trigger=trace.get("reason"), products32=trace.get("products32",0),
                              export_sha256=h.digest(folder/(row["id"]+".npz")),
                              manifest_sha256=h.digest(folder/"manifest.json")))
    h.require(h.summarize(records)==h.read(h.ROOT/"qualification.json"),"Summary mismatch")
    write("calls.csv",calls)
    return calls


def summarize(calls):
    groups=defaultdict(list)
    for row in calls:
        if not row["warmup"]:
            groups[row["case"],row["mode"]].append(row)
    fields=(*CLOCKS,"validation_seconds","iterations","steps_mixed","steps64","checks",
            "mixed_seconds","repair_seconds","finish_seconds","peak_allocated_bytes",
            "peak_reserved_bytes","residual","backward","eigenvalue","orthogonality","subspace")
    cells={}
    for (case,mode),rows in groups.items():
        cell=dict(case=case,mode=mode,valid=sum(r["valid"] for r in rows),validation_origin=rows[0]["validation_origin"])
        for field in fields:
            values=[r[field] for r in rows]
            cell[field]=median(values) if all(v is not None for v in values) else None
        times=[r["valid_seconds"] for r in rows]
        cell.update(valid_min=min(times) if all(t is not None for t in times) else None,
                    valid_max=max(times) if all(t is not None for t in times) else None)
        cells[case,mode]=cell
    scores=[]
    for case,(n,_,sparse_input) in h.CASES.items():
        modes={mode:cells[case,mode] for mode in h.MODES}
        eligible={m:r for m,r in modes.items() if r["valid"]==3}
        choices={"size": "F17" if n>=4096 and not sparse_input else "M0",
                 "retrospective":min(eligible,key=lambda m:eligible[m]["valid_seconds"])}
        for label, mode in {**{m:m for m in modes},**choices}.items():
            scores.append(dict(case=case,policy=label,selected=mode,**{
                k:modes["M0"][k]/modes[mode][k] if modes["M0"][k] and modes[mode][k] else None for k in CLOCKS}))
    write("cells.csv",list(cells.values()))
    write("speedups.csv",scores)
    for label in (*h.MODES,"size","retrospective"):
        rows=[r for r in scores if r["policy"]==label]
        print(label,{k:geometric_mean(r[k] for r in rows) for k in CLOCKS})
    print("valid",sum(r["valid"] for r in calls),"of",len(calls))
    for k in ("residual","backward","eigenvalue","orthogonality","subspace"):
        print(k,max(r[k] for r in calls))


if __name__ == "__main__":
    summarize(audit())
