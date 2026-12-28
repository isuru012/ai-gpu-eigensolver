"""Verify archived install receipts without printing URLs or machine identifiers."""
import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from urllib.parse import urlparse
from stage_k.common import require,save

def main(archive,out):
    expected={"torch":"2.11.0+cu126","numpy":"2.2.6","scipy":"1.15.3"}
    with tarfile.open(archive) as tf:
        def member(name):
            with tf.extractfile("environment/"+name) as stream:return stream.read()
        freeze=member("freeze.txt")
        pins={}
        for name in ("torch.json","numerical.json"):
            data=member(name)
            for i in json.loads(data)["install"]:
                meta=i["metadata"]
                pkg=meta["name"].lower()
                if not i.get("requested") or pkg not in expected:continue
                src=i["download_info"]
                host=urlparse(src["url"]).hostname
                require(host in {"download.pytorch.org","download-r2.pytorch.org","files.pythonhosted.org"},"Install host")
                sha=src["archive_info"]["hashes"]["sha256"]
                require(re.fullmatch("[a-f0-9]{64}",sha) and meta["version"]==expected[pkg]
                        and f"{pkg}=={expected[pkg]}".encode() in freeze.splitlines(),"Wheel provenance")
                pins[pkg]=dict(version=meta["version"],sha256=sha,host=host)
        require(set(pins)==set(expected),"Missing package proof")
        env=member("nvidia-smi.txt")
        driver=re.search(rb"(?m)^Driver Version\s*:\s*(\S+)",env)
        cuda=re.search(rb"(?m)^CUDA Version\s*:\s*(\S+)",env)
        require(driver and cuda and b"NVIDIA GeForce RTX 3090" in env,"Hardware evidence")
        save(out,dict(wheels=pins,driver=driver[1].decode(),driver_cuda=cuda[1].decode(),
                      freeze_sha256=hashlib.sha256(freeze).hexdigest(),
                      telemetry_sha256=hashlib.sha256(env).hexdigest()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
