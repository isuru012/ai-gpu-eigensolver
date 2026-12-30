"""Fixture-paired descriptive comparisons for a single completed ablation."""
import argparse,csv
import math
from pathlib import Path
from statistics import geometric_mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def analyze(folder):
    with (folder/"medians.csv").open(newline="",encoding="utf8") as f: rows=list(csv.DictReader(f))
    d={(r["fixture"],r["label"].removeprefix("cost-only-")):r for r in rows}
    specs=[(f"donor-GPU-{n}",f"3060ti-{n}",f"3090-{n}") for n in (2048,8192)]
    specs.extend((f"donor-size-{gpu}",f"{gpu}-2048",f"{gpu}-8192") for gpu in ("3060ti","3090"))
    pairs=[]
    for name,a,b in specs:
        for fixture in dict.fromkeys(r["fixture"] for r in rows):
            x,y=(d[fixture,k] for k in (a,b))
            for clock in ("solver_seconds","total_seconds","valid_seconds"):
                ratio=float(x[clock])/float(y[clock]) if x["valid"]==y["valid"]=="3" and x[clock] and y[clock] else None
                pairs.append(dict(contrast=name,fixture=fixture,layout="grid" if fixture.startswith("grid") else "dense",
                    numerator=a,denominator=b,clock=clock,ratio=ratio,log_ratio=math.log(ratio) if ratio else None))
    grouped=[]
    for name,_,_ in specs:
        for layout in ("dense","grid","all"):
            for clock in ("solver_seconds","total_seconds","valid_seconds"):
                v=[r["ratio"] for r in pairs if r["contrast"]==name and r["clock"]==clock and r["ratio"] is not None
                   and (layout=="all" or r["layout"]==layout)]
                grouped.append(dict(contrast=name,layout=layout,clock=clock,n=len(v),
                         geometric_mean=geometric_mean(v) if v else None,minimum=min(v,default=None),maximum=max(v,default=None)))
    for n,records in (("paired",pairs),("paired-aggregate",grouped)):
        with (folder/(n+".csv")).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,list(records[0]),lineterminator="\n");w.writeheader();w.writerows(records)
    fig,axs=plt.subplots(1,2,figsize=(9.8,3.6),layout="constrained",sharey=True)
    for ax,mode in zip(axs,("donor-size-","donor-GPU-")):
        val=[p for p in pairs if p["contrast"].startswith(mode) and p["clock"]=="valid_seconds" and p["ratio"]]
        fixtures=list(dict.fromkeys(p["fixture"] for p in val))
        for i,label in enumerate(dict.fromkeys(p["contrast"] for p in val)):
            chosen=[p for p in val if p["contrast"]==label]
            ax.scatter([fixtures.index(p["fixture"])+(i-.5)*.17 for p in chosen],[p["ratio"] for p in chosen],label=label)
        ax.axhline(1,color="#666",ls="--")
        ax.set_xticks(range(len(fixtures)),fixtures,rotation=35,ha="right",fontsize=8)
        ax.legend(frameon=False,fontsize=8)
    axs[0].set_ylabel("Paired ratio of median valid-solution times")
    axs[0].set_title("A  Donor size at fixed donor GPU",loc="left")
    axs[1].set_title("B  Donor GPU at fixed donor size",loc="left")
    for ext in ("png","pdf"):fig.savefig(folder/f"local-paired.{ext}",dpi=360)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);analyze(p.parse_args().folder)
