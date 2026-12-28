import csv
from statistics import geometric_mean as gm,median
from collections import defaultdict
import numpy as np
from .audit import OUT,export,ROOT,read,require

modes="M0 F8 F17 F25 M3a M3b M3c M3d M3e M3f Pair2 Cold17 Cold2".split()
times=["solver_seconds","total_seconds","valid_seconds"]
sizes=[512,2048,4096]


def tables():
    groups=defaultdict(list)
    for r in csv.DictReader((OUT/"calls.csv").open()):
        if r["warmup"]=="False":
            groups[int(r["batch"])].append(r)
    cells=defaultdict(dict)
    for batch,rs in groups.items():
        n,g,h,seed=[float(rs[0][k]) for k in ("n","g8","g13","seed")]
        m=rs[0]["mode"]
        x=dict(n=int(n),g8=g,g13=h,seed=int(seed),mode=m,batch=batch,order=int(rs[0]["position"]))
        for k in times+["steps_mixed","steps64","checks","mixed_s","repair_s","high_s","residual","eigenvalue",
                        "backward","orthogonality","subspace","peak_allocated_bytes","last_low","early_factor"]:
            x[k]=median(float(r[k]) for r in rs)
        v=[float(r["valid_seconds"]) for r in rs]
        x.update(minimum=min(v),maximum=max(v),spread=100*np.ptp(v)/median(v))
        cells[n,g,h,seed][m]=x
    for c in cells.values():
        for m,x in c.items():
            for key in times:
                x["speed_"+key]=c["M0"][key]/x[key]
            x["profile"]=x["valid_seconds"]/min(y["valid_seconds"] for y in c.values())
    return cells


def main():
    cells=tables()
    export("cells.csv",[x for c in cells.values() for x in c.values()])
    scores=[]
    for m in modes:
        row={"mode":m}
        for k in times:
            v=[gm(c[m]["speed_"+k] for key,c in cells.items() if key[0]==n) for n in sizes]
            row.update({k+str(n):s for s,n in zip(v,sizes)})
            row[k]=gm(v)
        require(abs(1/row["valid_seconds"]-read(ROOT/"selection.json")["ratios"][m])<1e-12,"selection")
        scores.append(row)
        print(m,*[round(row[k],4) for k in times],*[round(z,4) for z in v])
    export("speedups.csv",scores)
    pairs=[]
    for (n,g,h,seed),c in cells.items():
        if n!=4096:continue
        f,z=c["F17"],c["F25"]
        p=dict(g8=g,g13=h,seed=seed,best=min(c,key=lambda m:c[m]["valid_seconds"]),
               ratio=z["valid_seconds"]/f["valid_seconds"],solver=z["solver_seconds"]/f["solver_seconds"],
               low_ms=1000*(z["mixed_s"]-f["mixed_s"]),high_ms=1000*(z["high_s"]-f["high_s"]),
               finish_saved=f["steps64"]-z["steps64"],delta_ms=1000*(z["valid_seconds"]-f["valid_seconds"]),
               order=z["order"]-f["order"],overlap=max(z["minimum"],f["minimum"])<=min(z["maximum"],f["maximum"]))
        pairs.append(p)
        print(g,h,seed,p["best"],round(p["ratio"],4),round(p["solver"],4),p["overlap"])
    export("crossover.csv",pairs)
    for factor in ["g13","g8"]:
        for val in [.1,.0001]:
            ps=[p for p in pairs if p[factor]==val]
            cs=[c for key,c in cells.items() if key[0]==4096 and c["M0"][factor]==val]
            print(factor,val,*[round(gm(p[k] for p in ps),5) for k in ("ratio","solver")],
                  *[round(np.mean([p[k] for p in ps]),3) for k in ("low_ms","high_ms","finish_saved","delta_ms")],
                  *[round(gm(c["F17"][k] for c in cs),8) for k in ("early_factor","last_low")],
                  gm(c["F25"]["last_low"] for c in cs))
    for m in ["F17","F25","M3d","Cold17","Cold2","M3b"]:
        vals=[c[m] for key,c in cells.items() if key[0]==4096]
        print(m,"spread",median(x["spread"] for x in vals),"range",min(x["speed_valid_seconds"] for x in vals),max(x["speed_valid_seconds"] for x in vals))
    print("warm ratios",*[gm(c[cold]["valid_seconds"]/c[warm]["valid_seconds"] for key,c in cells.items() if key[0]==4096)
                           for cold,warm in [("Cold17","F17"),("Cold2","M3b")]])

if __name__=="__main__":
    main()
