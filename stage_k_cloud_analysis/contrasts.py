"""Derived cross-platform contrasts and forecast plots from audited CSVs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage_k_cloud_analysis.core import table

def read(p):
    with p.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))

def main(data,local):
    prior={r["method"]:r for r in read(local) if r["stage"]=="eval"}
    now={r["method"]:r for r in read(data/"summary.csv") if r["stage"]=="matched8192"}
    cells=[]
    for label,r in now.items():
        base=prior.get("K" if label.startswith("K-") else label)
        if base is None: continue
        for clock in ("solver_seconds","total_seconds","valid_seconds"):
            cells.append(dict(local_policy=base["method"],cloud_policy=label,clock=clock,
                              local_seconds=base[clock],cloud_seconds=r[clock],speedup=float(base[clock])/float(r[clock])))
    table(data/"matched_platforms.csv",cells)
    calls=read(data/"calls.csv")
    for metric in ("residual","eigenvalue","orthogonality","backward","subspace"):
        print(metric,max(float(r[metric]) for r in calls))
    series=[r for r in read(data/"forecasts.csv") if r["call"]=="1"]
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout="constrained",sharey=True)
    for ax,stage,title in zip(axes,("matched8192","fresh16384"),("A  Matched 8192","B  Fresh 16384")):
        for label,color,marker in (("K-local","#0072B2","o"),("K-cloud","#D55E00","s")):
            rows=[r for r in series if r["stage"]==stage and r["method"]==label]
            ax.plot([int(r["step"]) for r in rows],[int(r["fp64_now"]) for r in rows],marker=marker,color=color,label=label)
            r=rows[-1]
            ax.scatter(int(r["step"]),int(r["observed_at_switch"]),marker="x",color=color,s=64)
        ax.set_title(title,loc="left")
        ax.set_xlabel("Mixed-precision step")
        ax.set_xticks([10,15,20,25,30])
    axes[0].set_ylabel("Remaining FP64 iterations")
    axes[0].legend(frameon=False,title="× Observed after switch",fontsize=8)
    for fmt in ("pdf","png"): fig.savefig(data/f"cloud-forecasts.{fmt}",dpi=360)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path);p.add_argument("local",type=Path)
    main(**vars(p.parse_args()))
