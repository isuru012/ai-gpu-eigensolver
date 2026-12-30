"""Researcher-side audit. Reads sealed archives, writes derived data to a new directory."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from scipy import sparse
from scipy.linalg import subspace_angles

from phase3_profile.trace import lines
from stage_j_final import audit, batches, inputs, run
from stage_j_execution import live
from stage_j_execution.controller import slot_record

e,h = live.e,live.h
CLOCKS = ("solver_seconds","total_seconds","valid_seconds")
METRICS = ("residual","eigenvalue","orthogonality","backward","subspace")
NAMES = {"fixture-1":"KMNIST 4096","fixture-2":"thermomech_TK","fixture-3":"Controlled 3072"}


def csv_write(path, records):
    columns = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,columns)
        writer.writeheader()
        writer.writerows(records)


def independent_pairs(folder, job, prepared, record):
    with np.load(prepared/"a.npz",allow_pickle=False) as source:
        n=job["n"]
        a=(sparse.coo_matrix((source["data"],source["indices"]),shape=(n,n)).tocsr() if
           job["sparse"] else source["matrix"])
    with np.load(prepared/"reference.npz",allow_pickle=False) as source:
        ref,basis=source["values"],source["vectors"]
    norm=h.read(prepared/"meta.json")["norm"]
    limit=h.LIMITS
    for row in record["rows"]:
        export=folder/(row["id"]+".npz")
        with np.load(export,allow_pickle=False) as pair:
            values,vectors=pair["values"],pair["vectors"]
        h.require(values.shape==(8,) and vectors.shape==(n,8) and
                  values.dtype==vectors.dtype==np.float64 and np.isfinite(values).all()
                  and np.isfinite(vectors).all(),"Malformed holdout export")
        order=np.argsort(values)[::-1] if job["largest"] else np.argsort(values)
        values,vectors=values[order],vectors[:,order]
        r=np.linalg.norm(a@vectors-vectors*values,axis=0)
        eta=r/((norm+np.abs(values))*np.linalg.norm(vectors,axis=0))
        err=np.abs(values-ref)
        orth=float(np.linalg.norm(vectors.T@vectors-np.eye(8),"fro"))
        rank=int(np.linalg.matrix_rank(vectors))
        sub=float(np.sin(subspace_angles(basis,vectors)).max()) if rank==8 else None
        metrics=dict(residual=float(max(r)),eigenvalue=float(max(err)),orthogonality=orth,
                     backward=float(max(eta)),subspace=sub)
        for key,value in metrics.items():
            if value is None:
                h.require(row[key] is None,"Missing rank metric drift")
            else:
                np.testing.assert_allclose(value,row[key],rtol=1e-7,atol=2e-14)
        gates=dict(native=row["native_count"]>=8,rank=rank==8,
                   accuracy=metrics["residual"]<=limit["maximum_absolute_residual"] and
                   metrics["eigenvalue"]<=limit["maximum_absolute_eigenvalue_error"] and
                   orth<=limit["orthogonality_error_frobenius"])
        h.require(gates==row["gates"] and all(gates.values())==row["valid"],"Independent validation gate drift")
        yield metrics, [dict(pair=i+1,eigenvalue=float(values[i]),reference=float(ref[i]),
                             residual=float(r[i]),backward_error=float(eta[i]),
                             absolute_eigenvalue_error=float(err[i])) for i in range(8)],h.digest(export)


def slots(root, nominations):
    seen={}
    output=[]
    development=[]
    feedback=[]
    references=h.read(root/"development"/"registration.json")["references"]
    for job in e.schedule():
        t,r,a=(job[k] for k in ("trajectory","round","arm"))
        key=f"t{t}-r{r}-{a}"
        folder=root/"development"/key
        row=slot_record(folder,job)
        policy=row["config"]
        raw=row["proposal"]
        raw_config=json.dumps(policy,sort_keys=True)
        antecedent=seen.get((t,a,raw_config))
        if policy is not None:
            seen.setdefault((t,a,raw_config),r)
        tag="EVALUATED" if row["measured"] else "DUPLICATE" if policy is not None else "INVALID_SUBMISSION"
        receipt={}
        if a!="deterministic":
            inbox=root/"proposals"/key
            for filename,field in (("transport.json","transport_status"),("broker-status.json","broker_status")):
                if (inbox/filename).is_file():
                    receipt[field]=h.read(inbox/filename).get("status")
            if (inbox/"transport.json").is_file():
                receipt["transport_detail"]=h.read(inbox/"transport.json").get("detail")
            if (inbox/"request.json").is_file():
                incoming=h.read(inbox/"request.json")["history"]
                for item in incoming:
                    for p in item["feedback"]:
                        numerical=p.get("numerical")
                        h.require(a=="correctness_aware" or numerical is None,"Runtime-only numerical feedback leak")
                        feedback.append(dict(**job,shown_round=item["round"],workload=p.get("workload"),
                                         repeat=p.get("repeat"),status=p["status"],numerical=numerical is not None))
        ratios={}
        measurements=[p for rows in row["measured"].values() for p in rows]
        for case,rows in row["measured"].items():
            good=all(p["valid"] for p in rows)
            if good:
                ratios[case]=median(p["valid_seconds"] for p in rows)/references[str(t)][case]
            for p in rows:
                development.append(dict(**job,case=case,config=raw_config,**{
                    k:p.get(k) for k in ("id","status","valid","iterations","native_count","steps_mixed",
                                        "steps64","solver_seconds","total_seconds","valid_seconds",*METRICS)}))
        eligible=set(ratios)==set(e.DEVELOPMENT)
        output.append(dict(**job,disposition=tag,config=raw_config,prior_duplicate_round=antecedent,
                           response_available=bool(raw),measured_rows=len(measurements),
                           valid_measured=sum(p["valid"] for p in measurements),
                           unscored_measured=sum(p["status"]=="INTERRUPTED" for p in measurements),
                           eligible=eligible,development_cost=geometric_mean(ratios.values()) if eligible else None,
                           nominated=nominations[t,a]==r,**receipt))
    return output,development,feedback


def summarize(calls, labels):
    groups={}
    for call in calls:
        if not call["warmup"]:
            groups.setdefault(call["batch"],[]).append(call)
    cells={}
    for batch,rows in groups.items():
        data=dict(batch=batch,executions=len(rows),valid=sum(r["valid"] for r in rows),
                  mode=rows[0]["mode"],family=rows[0]["family"],
                  cost_route_fp64=sum(r["cost_route_fp64"] for r in rows),
                  mixed_finishes=sum(r["steps_mixed"]>0 for r in rows),
                  switch_reasons=json.dumps(dict(Counter(r["switch_reason"] for r in rows)),sort_keys=True))
        for key in (*CLOCKS,"validation_seconds","iterations","steps_mixed","steps64","residual_margin",
                    "residual_fraction",*METRICS):
            vals=[r[key] for r in rows if r[key] is not None]
            data[key]=median(vals) if vals else None
            if key in CLOCKS:
                data[key+"_iqr"]=float(np.diff(np.quantile(vals,[.25,.75]))[0]) if vals else None
        cells[batch]=data
    comparisons=[]
    baseline_labels=("M0","F17","F25","size")
    by_label={(r["case"],r["label"]):cells[f"final-{r['case']}-{r['source']}"] for r in labels}
    for label in labels:
        case,name,source=map(label.get,("case","label","source"))
        cell=by_label[case,name]
        row=dict(**label,fixture=NAMES[case],cached=source!=name,**cell)
        row["config"]=json.dumps(row["config"],sort_keys=True)
        for baseline in baseline_labels:
            for clock in CLOCKS:
                base=by_label[case,baseline][clock]
                candidate=cell[clock]
                row[f"speedup_{baseline}_{clock}"]=(base/candidate if base and candidate else None)
        comparisons.append(row)
    aggregate=[]
    for name in dict.fromkeys(r["label"] for r in comparisons):
        rows=[r for r in comparisons if r["label"]==name]
        complete=all(r["valid"]==r["executions"] for r in rows)
        rec=dict(label=name,workloads=len(rows),valid_label_measurements=sum(r["valid"] for r in rows),
                 labelled_measurements=sum(r["executions"] for r in rows),cached_workloads=sum(r["cached"] for r in rows))
        for baseline in baseline_labels:
            for clock in CLOCKS:
                key=f"speedup_{baseline}_{clock}"
                vals=[r[key] for r in rows]
                rec[key]=(geometric_mean(vals) if all(v is not None for v in vals) and
                    (complete or clock!="valid_seconds") else None)
        aggregate.append(rec)
    return comparisons,aggregate


def inspect(out):
    root=live.ROOT
    reg=live.committed()
    status=audit.completed(root,reg)
    nominations,closed,counts,decisions,_=status
    fixtures=inputs.read_and_stage(root/"final-inputs",e.HOLDOUT,reg,nominations,closed)
    jobs,labels=run.plan(root,fixtures,nominations,reg)
    h.require(h.read(run.PIN)==run.checkpoint(root,reg,status,jobs),"Final continuation registration")
    terminal=h.read(root/"final-manifest.json")
    expected=dict(registration=reg["pin"],holdout=reg["holdout"],summary=h.digest(root/"final.json"),
                  nominations=h.digest(root/"development"/"nominations.json"),
                  batches={name:h.digest(root/"evaluations"/name/"manifest.json") for name in jobs})
    h.require(terminal==expected and {p.name for p in (root/"evaluations").glob("final-*")}==set(jobs),
              "Terminal manifest or final inventory")
    records={}
    calls,pairs=[],[]
    for batch,(job,prepared,policy,estimate) in jobs.items():
        folder=root/"evaluations"/batch
        reservation,_=batches.planned(job,prepared,policy,estimate,reg)
        records[batch]=batches.replay(folder,reservation,prepared,reg)
        saved=h.read(folder/"result.json")
        for row,trace,(metrics,detail,pin) in zip(saved["rows"],lines(folder/"screen.jsonl"),
                                                 independent_pairs(folder,job,prepared,saved)):
            identity=dict(batch=batch,case=job["case"],fixture=NAMES[job["case"]],call=row["id"],warmup=row["warmup"])
            mode=reservation["batch"]["mode"]
            calls.append(dict(**identity,**{k:v for k,v in row.items() if k not in (*METRICS,"warmup")},
                              **metrics,mode=mode,family=policy["family"],
                              config=json.dumps(policy,sort_keys=True),export_sha256=pin,
                              manifest_sha256=terminal["batches"][batch],
                              cost_route_fp64=policy["family"]=="cost" and mode=="M0",
                              switch_reason=trace.get("reason") or "no_mixed_phase",
                              repair_seconds=trace.get("repair_s"),
                              mixed_seconds=trace.get("mixed_s"),fp64_seconds=trace.get("high_s",trace.get("stages",[{}])[0].get("seconds")),
                              residual_fraction=metrics["residual"]/h.LIMITS["maximum_absolute_residual"],
                              residual_margin=h.LIMITS["maximum_absolute_residual"]/metrics["residual"]
                              if metrics["residual"] else None))
            pairs.extend(dict(**identity,**p,export_sha256=pin) for p in detail)
    reporting=[{**row,"rows":records[f"final-{row['case']}-{row['source']}"]} for row in labels]
    h.require(reporting==h.read(root/"final.json") and len(calls)==4*len(jobs),"Final report replay")
    slot_rows,development,feedback=slots(root,nominations)
    comparisons,aggregate=summarize(calls,labels)
    scores={r["label"]:r for r in aggregate}
    paired=[dict(trajectory=t,a_over_d=scores[f"t{t}-runtime_only"]["speedup_M0_valid_seconds"]/
                 scores[f"t{t}-deterministic"]["speedup_M0_valid_seconds"],
                 b_over_d=scores[f"t{t}-correctness_aware"]["speedup_M0_valid_seconds"]/
                 scores[f"t{t}-deterministic"]["speedup_M0_valid_seconds"],
                 b_over_a=scores[f"t{t}-correctness_aware"]["speedup_M0_valid_seconds"]/
                 scores[f"t{t}-runtime_only"]["speedup_M0_valid_seconds"]) for t in e.TRAJECTORIES]
    out.mkdir(parents=True)
    for name,rows in (("holdout_calls",calls),("holdout_eigenpairs",pairs),("holdout_comparisons",comparisons),
                      ("aggregate",aggregate),("paired",paired),("slots",slot_rows),
                      ("development_measured",development),("feedback_inventory",feedback)):
        csv_write(out/(name+".csv"),rows)
    h.save(out/"audit.json",dict(terminal_sha256=h.digest(root/"final-manifest.json"),
                 continuation_sha256=h.digest(run.PIN), holdout_commitment=reg["holdout"], counts=counts,
                 slot_dispositions=decisions,final_calls=len(calls),final_valid=sum(r["valid"] for r in calls),
                 final_batches=len(jobs),final_pairs=len(pairs),frozen_nominations=len(nominations)))
    print(f"Verified {len(calls)} holdout calls and {len(pairs)} eigenpairs; archive {terminal['summary']}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    inspect(parser.parse_args().output)
