"""Compact analysis inputs for a completed, independently verified Stage N archive."""
import argparse
from pathlib import Path
from stage_k.common import inventory, read, require, save
from stage_l_ablation.cloud_audit import write_csv


def export(root,out):
    require((root/"summary.json").exists(),"Verify a completed campaign before export")
    out.mkdir()
    proposals=[]
    calls=[]
    batches=[]
    for path in sorted((root/"slots").iterdir()):
        require(read(path/"manifest.json")==inventory(path,("manifest.json",)),"Slot manifest")
        r=read(path/"result.json")
        a=r["inference"]
        proposals.append(dict(block=r["block"],round=r["round"],arm=r["arm"],policy=r["policy"],
            status=r["status"],gpu_slots=sum(map(len,r["evaluations"].values())),inference_seconds=a["seconds"],
            spend=a.get("expenditure"),**(a.get("usage") or {})))
    for path in sorted((root/"batches").iterdir()):
        require(read(path/"manifest.json")==inventory(path,("manifest.json",)),"Batch manifest")
        job=read(path/"reservation.json")
        result=read(path/"result.json")
        exit_receipt=read(path/"exit.json") if (path/"exit.json").exists() else {}
        batches.append(dict(batch=job["id"],split=job["split"],fixture=job["fixture"],policy=job["policy"],
            state=result["state"],protected_worker_seconds=exit_receipt.get("seconds"),
            dispatch_wall_seconds=exit_receipt.get("wall_seconds")))
        for row in result["rows"]:
            calls.append(dict(batch=job["id"],split=job["split"],fixture=job["fixture"],policy=job["policy"],
                batch_state=result["state"],warmup=row["call"]==0,
                **{k:v for k,v in row.items() if k not in ("fp64_history","forecasts","margin","gates")}))
    write_csv(out/"proposals.csv",proposals)
    write_csv(out/"calls.csv",calls)
    write_csv(out/"batches.csv",batches)
    save(out/"optimization-cost.json",dict(
        closed_proposals=len(proposals), reserved_gpu_slots=len(calls),
        returned_calls=sum(r["execution"]=="RETURNED" for r in calls),
        observed_proposal_wall_seconds=sum(p["inference_seconds"] or 0 for p in proposals),
        proposal_times_unobserved=sum(p["inference_seconds"] is None for p in proposals),
        observed_batch_dispatch_wall_seconds=sum(b["dispatch_wall_seconds"] or 0 for b in batches),
        batch_times_unobserved=sum(b["dispatch_wall_seconds"] is None for b in batches),
        expenditure_known_total=None,
        note="Dispatch includes protection and transport; validation is separately recorded per call."))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    export(**vars(parser.parse_args()))

