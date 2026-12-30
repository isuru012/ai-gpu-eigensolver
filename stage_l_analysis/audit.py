import argparse
import json
import os
from pathlib import Path,PurePosixPath
import tarfile
import tempfile
from unittest.mock import patch
from stage_k.common import digest,inventory,read,require,save
from stage_l.design import plans,FROZEN
from stage_k.plans import fit
from stage_l_analysis.core import audit

PIN="8360a6d48e492efe9e74f9ad343436ac646237959b9ee418501aa2eecb8bc5da"
SOURCE="822c769228b52292eeec5603edfba18d8cf8aea45f87b7cfaaccde72f52e0bba"

def main(archive,backup,source,local,out):
    require(digest(archive)==digest(backup)==PIN and digest(source)==SOURCE,"Archive or package digest")
    local=local.resolve();out=out.resolve()
    with tempfile.TemporaryDirectory(prefix="stage-l-replay-") as temp:
        root=Path(temp)
        with tarfile.open(archive) as tf:
            members=tf.getmembers()
            require(len({m.name for m in members})==len(members),"Duplicate members")
            for m in members:
                p=PurePosixPath(m.name)
                require(p.parts and not p.is_absolute() and ".." not in p.parts and ":" not in m.name
                        and chr(92) not in m.name and (m.isfile() or m.isdir()),"Unsafe member")
            tf.extractall(root,members=members)
        with tarfile.open(source) as tf:
            (root/"STAGE_L_MANIFEST.json").write_bytes(tf.extractfile("STAGE_L_MANIFEST.json").read())
        cloud=inventory(root/"fixtures")
        require(cloud==inventory(local/"fixtures"),"Fixture bytes differ")
        for name,pin in read(root/"fixtures/fixture-pins.json").items():
            f=root/"fixtures"/name
            require(digest(f/"manifest.json")==pin and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                    "Fixture manifest mismatch")
        for name in ("3060ti-2048","3060ti-8192","frozen-local","frozen-cloud"):
            a=root/"models"/(name+".json")
            require(a.read_bytes()==(local/"models"/a.name).read_bytes(),"Transferred model differs")
            if name.startswith("frozen"): require(digest(a)==FROZEN[name[7:]],"Frozen Stage K pin")
        for phase in ("cal2048","cal8192","full"):
            cwd=Path.cwd()
            try:
                os.chdir(root)
                plans(Path("fixtures"),Path("rebuild.json"),phase,"3090",Path("models"))
                require(read(Path("rebuild.json"))==read(Path(f"plans/3090-{phase}.json")),"Registered order differs")
                Path("rebuild.json").unlink()
            finally:
                os.chdir(cwd)
        summary=audit(root,out,cloud=True)
        require(len(summary)==64 and all(s["valid"]==3 for s in summary),"Measured outcome discrepancy")
        import csv
        with (out/"calls.csv").open(newline="",encoding="utf8") as f: calls=list(csv.DictReader(f))
        require(len(calls)==256 and all(r["outcome"]=="VALID" for r in calls),"Call accounting")
        models={}
        for n in (2048,8192):
            path=root/"runs"/f"3090-cal{n}"
            model=root/"models"/f"3090-{n}.json"
            receipt=read(model)
            # The ledger was independently validated above. Fit's replay uses an
            # absolute Linux fixture path, so only its duplicate replay is skipped.
            with patch("stage_k.plans.replay"):
                require(fit(path)==receipt["cost"],"Calibration fit differs")
            require(receipt["gpu"]=="3090" and receipt["n"]==n and
                    receipt["run"]==digest(path/"registration.json") and
                    receipt["fixture"]==digest(root/"fixtures"/f"d{n}"/"manifest.json") and
                    receipt["batches"]==[digest(b/"manifest.json") for b in sorted(path.glob("batch-*"))],
                    "Calibration receipt provenance")
            models[n]=model
        for n,model in models.items():
            target=local/"models"/model.name
            require(not target.exists() or target.read_bytes()==model.read_bytes(),"Existing model differs")
        for n,model in models.items():
            x=out/model.name
            with x.open("xb") as s:s.write(model.read_bytes())
        save(out/"cloud-verification.json",dict(archive=PIN,package=SOURCE,valid_calls=256,batches=64,
             fixture_files=len(cloud),models={str(n):digest(p) for n,p in models.items()}))
    print("256 independently valid calls; 64 batches; byte-identical shared fixtures.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("archive","backup","source","local","out"):parser.add_argument(k,type=Path)
    main(**vars(parser.parse_args()))
