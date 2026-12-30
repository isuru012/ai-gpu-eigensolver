"""Offline audit of the immutable cloud backup."""
import argparse
import csv
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import numpy as np
from stage_k.common import digest,inventory,read,require,save
from stage_k.fixtures import spectrum
from stage_k_cloud_analysis.core import audit, table

PIN="9a98f17fe2b8de0b24e7d54fa5014495f55373bded01be9ba94f0b613262d61e"

def main(archive,local,out):
    require(digest(archive)==PIN,"Backup SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=archive.parent,prefix="offline-replay-") as work:
        root=Path(work)
        with tarfile.open(archive) as tf:
            members=tf.getmembers()
            names=[m.name for m in members]
            require(len(set(names))==len(names),"Duplicate archive paths")
            for m in members:
                p=PurePosixPath(m.name)
                require(not p.is_absolute() and ".." not in p.parts and "\\" not in m.name
                        and ":" not in m.name and (m.isfile() or m.isdir()),"Unsafe archive entry")
            tf.extractall(root,members=members)
        same=inventory(root/"fixtures/matched8192")==inventory(local/"eval8192")
        require(same and digest(root/"plans/frozen-local.json")==digest(local/"cost.json"),"Matched input or fit drift")
        identities=[]
        for folder in sorted((root/"fixtures").iterdir()):
            meta=read(folder/"meta.json")
            require(read(folder/"manifest.json")==inventory(folder,("manifest.json",)),"Fixture manifest")
            n,k,b,seed=(meta[key] for key in ("n","k","block","seed"))
            p,g,d,u=spectrum(n,k,seed)
            a=np.load(folder/"matrix.npy",mmap_mode="r")
            require(a.shape==(n,n) and a.dtype==np.float64,"Dense matrix layout")
            for j in range(0,n,128):
                require(np.array_equal(a[j:j+128],g[p[j:j+128,None]^p]),"Matrix construction changed")
            del a
            with np.load(folder/"reference.npz") as ref:
                require(np.array_equal(ref["values"],d[:k]) and np.array_equal(ref["vectors"],u[:,:k]),"Exact reference changed")
            x=np.random.default_rng(seed+1).standard_normal((n,max(64,b)))[:,:b]
            archived_x=np.load(folder/"x.npy")
            np.testing.assert_allclose(x,archived_x,rtol=4*np.finfo(float).eps,atol=0)
            rng_differences=int(np.count_nonzero(x!=archived_x))
            identities.append(dict(fixture=folder.name,n=n,k=k,block=b,seed=seed,gap=meta["gap"],
                                   rng_rounding_differences=rng_differences,manifest_sha256=digest(folder/"manifest.json")))
        results=audit(root,out,cloud=True)
        table(out/"fixtures.csv",identities)
        with (out/"calls.csv").open(newline="",encoding="utf8") as f:
            calls=list(csv.DictReader(f))
        require(len(calls)==80,"Expected 80 call slots")
        save(out/"backup.json",dict(sha256=PIN,matched=same,local_model=digest(local/"cost.json"),
             cloud_model=digest(root/"plans/cloud-cost.json"),fit=read(root/"plans/cloud-cost.json"),
             outcomes={s:sum(r["outcome"]==s for r in calls) for s in sorted({r["outcome"] for r in calls})}))
        from stage_k_cloud_analysis.figures import plot
        plot(out,results)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("archive","local","out"): p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))


