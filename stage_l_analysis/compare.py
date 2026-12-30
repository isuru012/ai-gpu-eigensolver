"""Fixture-paired Stage L summaries. Technical timings are never independent units."""
import csv
import math
from pathlib import Path
from statistics import geometric_mean,mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from stage_l_analysis.core import table

CLOCK=("solver_seconds","total_seconds","valid_seconds")
GPU=("3060ti","3090")
LABELS=("M0","F17","F25","size","frozen-local","frozen-cloud","full-3060ti-2048",
        "full-3060ti-8192","full-3090-2048","full-3090-8192")
FIXTURES=("e2048-a","e8192-a","e2048-b","e8192-b","grid32x64","grid64x128")

def load(p):
    with p.open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))

def main(root):
    by={}
    calls=[]
    errors=[]
    for directory,gpu in zip(("local","cloud"),GPU):
        sub=root/directory
        for r in load(sub/"summary.csv"):
            if r["stage"].endswith("-full"):
                by[gpu,r["fixture"],r["method"]]=r
        calls.extend(dict(exec_gpu=gpu,**r) for r in load(sub/"calls.csv"))
        errors.extend(dict(exec_gpu=gpu,**r) for r in load(sub/"forecasts.csv")
                      if r["stage"].endswith("-full") and r["warmup"]=="False" and r["error"])
    table(root/"comparison.csv",[dict(exec_gpu=gpu,layout="sparse" if f.startswith("grid") else "dense",**by[gpu,f,m])
                      for gpu in GPU for f in FIXTURES for m in LABELS])
    table(root/"calls.csv",calls)
    table(root/"switch-forecast-errors.csv",errors)
    aggregates=[]
    paired=[]
    for gpu in GPU:
        for subset,fixtures in (("all",FIXTURES),("dense",FIXTURES[:4]),("sparse",FIXTURES[4:])):
            for method in LABELS:
                for clock in CLOCK:
                    vals=[float(by[gpu,f,method][clock+"_speedup"]) for f in fixtures
                          if by[gpu,f,method][clock+"_speedup"]]
                    loo=[geometric_mean(vals[:i]+vals[i+1:]) for i in range(len(vals))] if len(vals)>1 else []
                    aggregates.append(dict(gpu=gpu,subset=subset,method=method,clock=clock,n=len(vals),
                        speedup=geometric_mean(vals) if vals else None,
                        min_fixture=min(vals,default=None),max_fixture=max(vals,default=None),
                        loo_min=min(loo,default=None),loo_max=max(loo,default=None)))
    def ratio(gpu,f,slow,fast,clock):
        a,b=(by[gpu,f,m][clock] for m in (slow,fast))
        if clock=="valid_seconds" and any(by[gpu,f,m]["valid"]!="3" for m in (slow,fast)): return None
        return math.log(float(a)/float(b)) if a and b else None
    for f in FIXTURES:
        for clock in CLOCK:
            for method in LABELS:
                a,b=(by[g,f,method][clock] for g in GPU)
                complete=all(by[g,f,method]["valid"]=="3" for g in GPU)
                effect=math.log(float(a)/float(b)) if a and b and (clock!="valid_seconds" or complete) else None
                paired.append(dict(fixture=f,clock=clock,execution_gpu="paired",contrast=f"execute-3090:{method}",log_ratio=effect))
            contrasts={}
            for gpu in GPU:
                contrasts[gpu]={}
                for n in (2048,8192):
                    contrasts[gpu][f"fit-GPU-at-{n}"]=ratio(gpu,f,f"full-3060ti-{n}",f"full-3090-{n}",clock)
                for donor in GPU:
                    contrasts[gpu][f"fit-size-for-{donor}"]=ratio(gpu,f,f"full-{donor}-2048",f"full-{donor}-8192",clock)
                a,b=(contrasts[gpu][f"fit-GPU-at-{n}"] for n in (2048,8192))
                contrasts[gpu]["fit-GPU-by-size"] = b-a if a is not None and b is not None else None
                for label,effect in contrasts[gpu].items():
                    paired.append(dict(fixture=f,clock=clock,execution_gpu=gpu,contrast=label,log_ratio=effect))
            for label in contrasts[GPU[0]]:
                a,b=(contrasts[g][label] for g in GPU)
                paired.append(dict(fixture=f,clock=clock,execution_gpu="paired",contrast="execution-by-"+label,
                                   log_ratio=b-a if a is not None and b is not None else None))
    table(root/"policy-aggregates.csv",aggregates)
    table(root/"paired-contrasts.csv",paired)
    fig,axes=plt.subplots(1,2,figsize=(11.2,5.2),layout="constrained",sharey=True)
    matrices=[np.array([[float(by[g,f,m]["valid_seconds_speedup"] or "nan") for f in FIXTURES] for m in LABELS]) for g in GPU]
    low=min(.99,*(np.nanmin(v) for v in matrices)); high=max(1.01,*(np.nanmax(v) for v in matrices))
    for ax,g,v in zip(axes,GPU,matrices):
        img=ax.imshow(v,cmap="RdBu",norm=TwoSlopeNorm(1,vmin=low,vmax=high),aspect="auto")
        for i,j in np.ndindex(v.shape):
            val=v[i,j]
            ax.text(j,i,f"{val:.2f}" if np.isfinite(val) else "—",ha="center",va="center",fontsize=8,
                    color="white" if np.mean(img.cmap(img.norm(val))[:3])<.44 else "#111")
        ax.set_xticks(range(6),FIXTURES,rotation=35,ha="right",fontsize=8)
        ax.set_yticks(range(10),LABELS)
        ax.axvline(3.5,color="#666",lw=.8)
        ax.set_title("RTX "+g.upper(),loc="left")
    fig.colorbar(img,ax=axes,label="M0 / policy valid-solution time")
    save(fig,root,"paired-performance")
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.8),layout="constrained",sharey=True)
    for ax,g in zip(axes,GPU):
        for sparse,color in ((False,"#0072B2"),(True,"#D55E00")):
            sub=[r for r in errors if r["exec_gpu"]==g and r["call"]=="1" and r["fixture"].startswith("grid")==sparse]
            ax.scatter([float(r["observed_at_switch"]) for r in sub],[float(r["fp64_now"]) for r in sub],
                       color=color,alpha=.8,label="Sparse grids" if sparse else "Dense")
        ax.plot([8,400],[8,400],"--",color="#666")
        ax.set(xscale="log",yscale="log",xlabel="Observed FP64 finishing steps")
        ax.set_title("RTX "+g.upper(),loc="left")
    axes[0].set_ylabel("Forecast at actual switch")
    axes[0].legend(frameon=False)
    save(fig,root,"paired-forecasts")

def save(fig,root,name):
    for ext in ("pdf","png"):fig.savefig(root/f"{name}.{ext}",dpi=360)
    plt.close(fig)

if __name__=="__main__":
    from sys import argv
    main(Path(argv[1]))
