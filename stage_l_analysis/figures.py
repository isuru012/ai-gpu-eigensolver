"""Create preliminary cloud figures and per-policy contrasts from audited rows."""
import csv
from pathlib import Path
from statistics import geometric_mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stage_l_analysis.core import table

def load(root,name):
    with (root/(name+".csv")).open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))

def main():
    root=Path("stage_l_analysis/data")
    rows=[r for r in load(root,"summary") if r["stage"]=="3090-full"]
    labels=["M0","F17","F25","size","frozen-local","frozen-cloud","full-3060ti-2048","full-3060ti-8192","full-3090-2048","full-3090-8192"]
    fixtures=list(dict.fromkeys(r["fixture"] for r in rows))
    by={(r["method"],r["fixture"]):r for r in rows}
    keys={"dense":fixtures[:4],"grids":fixtures[4:],"all":fixtures}
    table(root/"policy-contrasts.csv",[dict(method=l,subset=subset,fixtures=len(cases),
        **{clock:geometric_mean(float(by[l,n][clock]) for n in cases)
        for clock in ("solver_seconds_speedup","total_seconds_speedup","valid_seconds_speedup")})
        for l in labels for subset,cases in keys.items()])
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.7),layout="constrained",width_ratios=(1.3,1))
    v=np.array([[float(by[l,n]["valid_seconds_speedup"]) for n in fixtures] for l in labels])
    from matplotlib.colors import TwoSlopeNorm
    h=a.imshow(v,cmap="RdBu",norm=TwoSlopeNorm(vcenter=1,vmin=min(.99,v.min()),vmax=max(1.01,v.max())),aspect="auto")
    for i,j in np.ndindex(v.shape):
        a.text(j,i,f"{v[i,j]:.2f}",ha="center",va="center",fontsize=8,
               color="white" if np.mean(h.cmap(h.norm(v[i,j]))[:3])<.47 else "#111")
    a.set_xticks(range(len(fixtures)),fixtures,rotation=30,ha="right")
    a.set_yticks(range(len(labels)),labels)
    a.set_title("A  Time-to-valid-solution speedup",loc="left")
    fig.colorbar(h,ax=a,label="M0 / policy")
    f=[x for x in load(root,"forecasts") if x["stage"]=="3090-full" and x["call"]=="1" and x["error"]]
    for grid,color,label in ((False,"#0072B2","Dense"),(True,"#D55E00","Sparse grid")):
        g=[x for x in f if x["fixture"].startswith("grid")==grid]
        b.scatter([float(x["observed_at_switch"]) for x in g],[float(x["fp64_now"]) for x in g],
                  c=color,label=label,alpha=.77)
    b.plot([8,320],[8,320],"--",color="#777")
    b.set(xscale="log",yscale="log",xlabel="Observed FP64 finishing steps",ylabel="Predicted FP64 finishing steps")
    b.set_title("B  Forecasts at actual switches",loc="left")
    b.legend(frameon=False)
    for fmt in ("png","pdf"):fig.savefig(root/f"cloud-preliminary.{fmt}",dpi=360)

if __name__=="__main__": main()
