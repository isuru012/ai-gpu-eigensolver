"""Complete offline replay of the paired Stage L campaign."""
import argparse
import csv
from pathlib import Path
from stage_k.common import digest, require, read, inventory, save
from stage_k.plans import fit
from stage_l.design import FROZEN
from stage_l_analysis.audit import main as audit_cloud
from stage_l_analysis.core import audit
from stage_l_analysis.environment import main as environment

def replay(archive,backup,source,local,out):
    out.mkdir()
    readypin=read(Path("stage_l_analysis/data/local-readiness.json"))
    require(digest(local/"plans/3060ti-full.json")==readypin["plan"],"Local evaluation plan pin")
    require({p.name:digest(p) for p in (local/"models").glob("*.json")}==readypin["profiles"],"Local model set")
    for n in (2048,8192):
        p=local/"runs"/f"3060ti-cal{n}"
        m=read(local/"models"/f"3060ti-{n}.json")
        require(m["gpu"]=="3060ti" and m["n"]==n and m["cost"]==fit(p) and
                m["run"]==digest(p/"registration.json") and
                m["fixture"]==digest(local/"fixtures"/f"d{n}"/"manifest.json") and
                m["batches"]==[digest(b/"manifest.json") for b in sorted(p.glob("batch-*"))],
                "Local calibration provenance")
    for n,sha in FROZEN.items():
        require(digest(local/"models"/f"frozen-{n}.json")==sha,"Frozen model pin")
    for n,sha in read(local/"fixtures/fixture-pins.json").items():
        f=local/"fixtures"/n
        require(digest(f/"manifest.json")==sha and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                "Local fixture identity")
    audit(local,out/"local")
    print("3060 Ti archive revalidated",flush=True)
    audit_cloud(archive,backup,source,local,out/"cloud")
    environment(archive,out/"cloud/environment.json")
    counts={}
    for label in ("local","cloud"):
        with (out/label/"calls.csv").open(newline="",encoding="utf8") as s:
            rows=list(csv.DictReader(s))
        require(len(rows)==256 and len({(r["stage"],r["batch"],r["call"]) for r in rows})==256,
                "Call identity")
        from collections import Counter
        counts[label]=dict(Counter(r["outcome"] for r in rows))
    save(out/"combined-verification.json",dict(slots=512,outcomes=counts,local_plan=readypin["plan"],
         fixture_manifest=digest(local/"fixtures/fixture-pins.json"),profiles=readypin["profiles"],
         archive=digest(archive)))
    print(counts)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("archive","backup","source","local","out"):p.add_argument(key,type=Path)
    replay(**vars(p.parse_args()))
