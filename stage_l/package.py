"""Stage L allowlist layered on the unchanged Stage K package."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from stage_k.common import ROOT,digest,require
from stage_k.package import FILES as BASE

FILES=BASE+["STAGE_L_PROTOCOL.md","STAGE_L_RUNBOOK.md"]+[
    "stage_l/"+name for name in ("run.py","design.py","package.py","test_stage_l.py","checkpoint.py")]

def pins():
    return {f:digest(ROOT/f) for f in FILES}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path,nargs="?")
    a=p.parse_args()
    if a.archive:
        data=json.dumps(pins(),sort_keys=True).encode()
        with tarfile.open(a.archive,"x:gz") as tf:
            for f in FILES: tf.add(ROOT/f,arcname=f)
            item=tarfile.TarInfo("STAGE_L_MANIFEST.json")
            item.size=len(data)
            tf.addfile(item,io.BytesIO(data))
        print(digest(a.archive),a.archive)
    else:
        require(pins()==json.loads((ROOT/"STAGE_L_MANIFEST.json").read_text()),"Stage L package identity")
