"""CPU fixture and prespecified schedule preparation."""
import argparse
from pathlib import Path
import tarfile
import numpy as np
from stage_k.common import digest, inventory, read, require, save
from stage_k.fixtures import prepare
from gpu_convergence.analysis import grid_reference
from gpu_performance.cases import make_problem

DEV={2048:"d2048",8192:"d8192"}
EVAL=("e2048-a","e8192-a","e2048-b","e8192-b","grid32x64","grid64x128")
HARDWARE=("3060ti","3090","a100")
FROZEN={"local":"e9f80fbfce8cf71462a9475df999303cdad0ecfeb134896cb6e8a4e0a8b28c16",
        "cloud":"a6cc34788f707f927e014771d2145f8baddfbcf42ccd5242515ef00e66b01dca"}
BACKUP="9a98f17fe2b8de0b24e7d54fa5014495f55373bded01be9ba94f0b613262d61e"

def grid(out,shape,seed):
    d,_,end,_,u=grid_reference(shape,8)
    require(end==8 and d[8]-d[7]>1e-10,"Unresolved target subspace")
    a,x,_=make_problem(dict(family="grid",grid=shape,k=8,block=13),0,seed)
    require(np.linalg.norm(a@u-u*d[:8],axis=0).max()<=1e-9,"Analytic grid reference")
    coo=a.tocoo()
    out.mkdir()
    np.savez(out/"a.npz",indices=np.vstack((coo.row,coo.col)).astype("int64"),data=coo.data)
    np.save(out/"x.npy",x)
    np.savez(out/"reference.npz",values=d[:8],vectors=u)
    save(out/"meta.json",dict(n=len(x),k=8,block=13,norm=float(d[-1]),gap=float(d[8]-d[7]),seed=seed,
         sparse=True,largest=False,tol=5e-9,nnz=a.nnz))
    save(out/"manifest.json",inventory(out))

def fixtures(root):
    root.mkdir()
    for name,n,seed in (("d2048",2048,31100),("d8192",8192,31110),
                        ("e2048-a",2048,32100),("e8192-a",8192,32110),
                        ("e2048-b",2048,32200),("e8192-b",8192,32210)):
        prepare(root/name,"dense",n,8,13,seed)
    grid(root/"grid32x64",(32,64),32301)
    grid(root/"grid64x128",(64,128),32311)
    save(root/"fixture-pins.json",{n:digest(root/n/"manifest.json") for n in (*DEV.values(),*EVAL)})

def load_profile(folder,gpu,n,fixture):
    receipt=read(folder/f"{gpu}-{n}.json")
    require(receipt["gpu"]==gpu and receipt["n"]==n and receipt["fixture"]==fixture,"Crossed calibration provenance")
    return receipt["cost"],digest(folder/f"{gpu}-{n}.json")

def plans(root,target,phase,hardware,models):
    require(hardware in HARDWARE,"GPU label")
    fixtures_pin=read(root/"fixture-pins.json")
    if phase.startswith("cal"):
        n=int(phase[3:])
        names=[DEV[n]]
    else:
        names=list(EVAL if hardware!="a100" else EVAL[:2])
        if phase=="cost-only":
            require(hardware!="a100","A100 pilot has separate scope")
    rows=[]
    for i,name in enumerate(names):
        fixture=root/name
        require(digest(fixture/"manifest.json")==fixtures_pin[name],"Shared fixture pin")
        n=read(fixture/"meta.json")["n"]
        jobs=[("M0","M0",None,None),("F17","F17",None,None)]
        if not phase.startswith("cal"):
            jobs.extend((s,s,None,None) for s in ("F25","size"))
            if phase!="cost-only":
                for label,pin in FROZEN.items():
                    f=models/f"frozen-{label}.json"
                    require(digest(f)==pin,"Historical profile changed")
                    jobs.append((f"frozen-{label}","K",read(f),pin))
            donors=(hardware,) if hardware=="a100" else HARDWARE[:2]
            if phase=="cost-only":
                jobs=[]
                anchor,_=load_profile(models,"3090",2048,fixtures_pin[DEV[2048]])
            for donor in donors:
                for size in ((n,) if hardware=="a100" else DEV):
                    p,pin=load_profile(models,donor,size,fixtures_pin[DEV[size]])
                    if phase=="cost-only":
                        p={**p,**{k:anchor[k] for k in ("rho","baseline","finish17")}}
                    jobs.append((f"{phase}-{donor}-{size}","K",p,pin))
        rot=(i+(1 if hardware=="3090" else 0))%len(jobs)
        jobs=jobs[rot:]+jobs[:rot]
        if hardware=="3090" and not phase.startswith("cal"): jobs=jobs[::-1]
        for label,method,cost,pin in jobs:
            rows.append(dict(fixture=fixture.as_posix(),label=label,method=method,hardware=hardware,
                             split="development" if phase.startswith("cal") else "evaluation",
                             probe=phase.startswith("cal") and method=="F17",cost=cost,bundle=None,source_pin=pin))
    save(target,rows)
    print(len(rows),"batches;",4*len(rows),"call slots")

def fit(root,out):
    from stage_k.plans import fit as fit_model
    from stage_k.run import fixtures as metadata
    batches=sorted(root.glob("batch-*"))
    require(len(batches)==2,"Expected two calibration batches")
    receipts=[read(b/"reservation.json") for b in batches]
    job=receipts[0]
    gpu=job["hardware"]
    fixture=Path(job["fixture"])
    require(all(r["fixture"]==str(fixture) and r["hardware"]==gpu and r["split"]=="development"
                for r in receipts) and fixture.name in DEV.values(),"Calibration split identity")
    require(all(read(b/"environment.json")["gpu"].endswith({"3060ti":"RTX 3060 Ti","3090":"RTX 3090","a100":""}[gpu])
                and (gpu!="a100" or "A100" in read(b/"environment.json")["gpu"]) for b in batches),"Device evidence")
    save(out,dict(gpu=gpu,n=metadata(fixture)["n"],fixture=digest(fixture/"manifest.json"),cost=fit_model(root),
                  run=digest(root/"registration.json"),batches=[digest(b/"manifest.json") for b in batches]))

def historical(out,local,archive):
    require(digest(local)==FROZEN["local"] and digest(archive)==BACKUP,"Stage K historical source receipt")
    with tarfile.open(archive) as tf:
        data=tf.extractfile("plans/cloud-cost.json").read()
    from hashlib import sha256
    require(sha256(data).hexdigest()==FROZEN["cloud"],"Cloud calibration pin")
    with (out/"frozen-cloud.json").open("xb") as f: f.write(data)
    with (out/"frozen-local.json").open("xb") as f: f.write(local.read_bytes())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(dest="action",required=True)
    for action,fields in (("fixtures",("root",)),("fit",("root","out")),
                          ("historical",("out","local","archive")),("plans",("root","target","phase","hardware","models"))):
        sub=subs.add_parser(action)
        for field in fields: sub.add_argument(field,type=str if field in ("phase","hardware") else Path)
    a=vars(p.parse_args())
    action=a.pop("action")
    if action=="plans": require(a["phase"] in ("cal2048","cal8192","full","cost-only"),"Unknown phase")
    globals()[action](**a)
