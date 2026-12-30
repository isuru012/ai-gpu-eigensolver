"""Create create-only paired direct-transfer/recalibration plans."""
import argparse
from pathlib import Path
from stage_k.common import digest,read,save,require

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("frozen_local",type=Path)
    p.add_argument("cloud_fit",type=Path)
    p.add_argument("fixtures",nargs="+")
    a=p.parse_args()
    local,cloud=(read(f) for f in (a.frozen_local,a.cloud_fit))
    require(a.frozen_local.resolve()!=a.cloud_fit.resolve(),"Separate calibration receipts required")
    variants=[("M0","M0",None),("F17","F17",None),("F25","F25",None),("size","size",None),
              ("K-local","K",a.frozen_local),("K-cloud","K",a.cloud_fit)]
    plan=[]
    for i,f in enumerate(a.fixtures):
        for label,method,cost in variants[i%6:]+variants[:i%6]:
            plan.append(dict(fixture=f,method=method,label=label,split="evaluation",probe=False,
                             cost=read(cost) if cost else None,bundle=None,
                             source_pin=digest(cost) if cost else None))
    save(a.output,plan)
    print(len(plan),"batches;",4*len(plan),"call slots")
