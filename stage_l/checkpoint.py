"""Create-only checkpoint from a paused campaign. No environments or credentials."""
import argparse
import json
from pathlib import Path, PurePosixPath
import tarfile
from stage_k.common import digest,inventory,read,require

def check(root):
    for plan in (root/"runs").glob("*/registration.json"):
        for b in plan.parent.glob("batch-*"):
            if (b/"manifest.json").exists():
                require(read(b/"manifest.json")==inventory(b,("manifest.json",)),"Batch changed")
    fixtures=root/"fixtures"
    for name,pin in read(fixtures/"fixture-pins.json").items():
        folder=fixtures/name
        require(digest(folder/"manifest.json")==pin and
                read(folder/"manifest.json")==inventory(folder,("manifest.json",)),"Fixture changed")

def backup(root,out):
    from contextlib import ExitStack
    from stage_k.lock import lock
    with ExitStack() as stack:
        for folder in sorted((root/"runs").iterdir()):
            if folder.is_dir(): stack.enter_context(lock(folder/".lock"))
        check(root)
        with tarfile.open(out,"x:") as tf:
            for name in ("fixtures","models","plans","runs","logs","environment"):
                if (root/name).exists(): tf.add(root/name,arcname=name)
    with out.with_suffix(out.suffix+".sha256").open("x",encoding="ascii") as f:
        f.write(f"{digest(out)}  {out.name}\n")

def restore(archive,out):
    pin,name=archive.with_suffix(archive.suffix+".sha256").read_text(encoding="ascii").strip().split(maxsplit=1)
    require(name==archive.name and digest(archive)==pin,"Checkpoint SHA-256")
    require(out.is_dir(),"Restore into the project root containing verified source")
    with tarfile.open(archive) as tf:
        members=tf.getmembers()
        require(len({m.name for m in members})==len(members),"Duplicate archive paths")
        permitted={"fixtures","models","plans","runs","logs","environment"}
        for m in members:
            p=PurePosixPath(m.name)
            require(p.parts and p.parts[0] in permitted and ".." not in p.parts and "\\" not in m.name
                    and ":" not in m.name and (m.isdir() or m.isfile()),"Unsafe archive member")
        require(all(not (out/p).exists() for p in permitted),"Restore requires unused output directories")
        tf.extractall(out,members=members)
    check(out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("backup","restore"))
    p.add_argument("root",type=Path)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    if a.action=="backup": backup(a.root,a.archive)
    else: restore(a.archive,a.root)
