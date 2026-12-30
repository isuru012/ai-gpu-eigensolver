"""Export all sealed Stage M slots, including operational failures."""
import argparse
import csv
from pathlib import Path

from stage_k.common import inventory, read, require


def export(root, output):
    rows=[]
    for split in ("development","holdout"):
        for batch in sorted((root/f"runs-{split}").glob("batch-*")):
            require(read(batch/"manifest.json")==inventory(batch,("manifest.json",)), "Batch manifest mismatch")
            job=read(batch/"reservation.json")
            for result in read(batch/"results.json"):
                row=dict(split=split,fixture=job["name"],batch=batch.name,**result)
                metrics=row.pop("metrics",{})
                row.pop("forecasts",None)
                errors=metrics.pop("backward_errors",[])
                row.update(metrics,max_backward=max((x for x in errors if x is not None),default=None))
                rows.append(row)
    require(rows,"No sealed calls")
    with output.open("x",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    export(a.root,a.output)
