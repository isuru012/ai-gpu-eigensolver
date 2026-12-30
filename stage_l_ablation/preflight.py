"""Verify and register cost-only schedules without starting CUDA."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from collections import Counter
from stage_l.design import plans,EVAL,FROZEN
from stage_k.common import digest,inventory,read,require,save,GIB
from stage_k.run import estimate


PRIOR=("rho","baseline","finish17")
COST=("cast","repair","fp64","mixed","monitor")
DONORS=("3060ti","3090")
FIT_HASHES={
 "3060ti-2048":"5d7df36b4c5af4419adf8b1e58266908ba81dbA21ba455b2f7b21cbfcfbd58d2".lower(),
 "3060ti-8192":"2c3eab178f3bf4c8a3a0df802d9ca3e77a1eefeab3206546a25e2636239d1ff6",
 "3090-2048":"7cc48c1de8528cdb5dcdf4f9426defd64dea30d93233f4c97ef69858ecc86f45",
 "3090-8192":"fa1daaa7eac5c81416bc6f241a4ea9cfefae091a0ad02f4c5c12f4a3664ffc7f",
}
# SHA of fixture-pins.json from the completed paired audit.
FIXTURE_PIN="739ad2055d95417a7918eed7c870f00356b4381d7298a9ce2b43deb7b18ff2bf"

def verify(root,plan,gpu):
    fixtures=root/"fixtures"
    models=root/"models"
    require(gpu in DONORS and digest(fixtures/"fixture-pins.json")==FIXTURE_PIN,"Shared fixture commitment")
    pins=read(fixtures/"fixture-pins.json")
    profiles={}
    for label,pin in FIT_HASHES.items():
        path=models/f"{label}.json"
        require(digest(path)==pin,"Frozen donor receipt changed")
        profiles[label]=read(path)["cost"]
    for label,pin in FROZEN.items():
        require(digest(models/f"frozen-{label}.json")==pin,"Frozen Stage K policy changed")
    anchor={k:profiles["3090-2048"][k] for k in PRIOR}
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)/"expected.json"
        plans(fixtures,p,"cost-only",gpu,models)
        expected=read(p)
    rows=read(plan)
    require(rows==expected and len(rows)==24,"Registered ordering or batch count changed")
    budgets=[]
    for name in EVAL:
        f=fixtures/name
        require(digest(f/"manifest.json")==pins[name] and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                f"Fixture bytes changed: {name}")
        m=read(f/"meta.json")
        budgets.append(estimate(m,True))
    for r in rows:
        donor=r["label"].removeprefix("cost-only-")
        cost=r["cost"]
        require(set(cost)==set(PRIOR+COST) and {k:cost[k] for k in PRIOR}==anchor and
                {k:cost[k] for k in COST}=={k:profiles[donor][k] for k in COST}
                and r["source_pin"]==FIT_HASHES[donor] and r["hardware"]==gpu and r["method"]=="K"
                and not r["probe"] and r["bundle"] is None,"Only registered cost fields may differ")
    require(Counter(Path(r["fixture"]).name for r in rows)==dict.fromkeys(EVAL,4),"Fixture coverage")
    return anchor,max(budgets)

def main(root,plan,gpu,receipt,register=False,live=False):
    anchor,budget=verify(root,plan,gpu)
    expected=dict(hardware=gpu,plan_sha256=digest(plan),prior=anchor,profiles=FIT_HASHES,
                  fixture_pins_sha256=FIXTURE_PIN,batches=24,slots=96)
    if register: save(receipt,expected)
    else: require(read(receipt)==expected,"Ablation receipt changed")
    if live:
        require(os.name=="nt" and gpu=="3060ti","Local Windows memory gate only")
        raw=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,memory.free",
             "--format=csv,noheader,nounits"],text=True)
        name,memory=(s.strip() for s in raw.strip().split(","))
        free=int(memory)*2**20
        from stage_l_analysis.preflight import available_host
        host=available_host()
        require(name.endswith("RTX 3060 Ti") and free>=budget and host>=2*budget,
                "Live local memory or hardware gate")
        print(f"Available GPU {free/GIB:.3f} GiB and host {host/GIB:.3f} GiB; gates {budget/GIB:.3f} and {2*budget/GIB:.3f} GiB")
    print(gpu,"24 batches / 96 slots; common prior",anchor,"; verified")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("plan",type=Path)
    p.add_argument("gpu",choices=DONORS);p.add_argument("receipt",type=Path)
    p.add_argument("--register",action="store_true");p.add_argument("--live",action="store_true")
    main(**vars(p.parse_args()))


