"""Render figures from the immutable derived CSVs. No solver or device access."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np


LABELS = ("M0","F17","F25","size","t1-deterministic","t1-runtime_only","t1-correctness_aware",
          "t2-deterministic","t2-runtime_only","t2-correctness_aware")
DISPLAY = ("M0","F17","F25","Size rule","T1 deterministic","T1 runtime only","T1 correctness aware",
           "T2 deterministic","T2 runtime only","T2 correctness aware")
ARMS = ("deterministic","runtime_only","correctness_aware")
ARM_NAMES = ("Deterministic","Runtime only","Correctness aware")
COLORS = ("#595959","#0072B2","#D55E00")
CASES=("fixture-1","fixture-2","fixture-3")
CASE_NAMES=("KMNIST 4,096","thermomech_TK","Controlled 3,072")


def load(root,name):
    with (root/(name+".csv")).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig,out,name):
    for ext in ("pdf","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=360,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def speed_and_accuracy(data,out):
    results = load(data,"holdout_comparisons")
    rows = {(r["label"],r["case"]):r for r in results}
    values = np.array([[float(rows[label,case]["speedup_M0_valid_seconds"]) for case in CASES]
                       for label in LABELS])
    fig,(a,b) = plt.subplots(1,2,figsize=(10.7,5.25),width_ratios=(1.23,1),layout="constrained")
    heat=a.imshow(values,aspect="auto",cmap="RdBu",
                  norm=TwoSlopeNorm(vmin=min(.99,values.min()),vcenter=1.,vmax=max(1.01,values.max())))
    for i,label in enumerate(LABELS):
        for j,case in enumerate(CASES):
            cached = rows[label,case]["cached"]=="True"
            val=values[i,j]
            rgba=heat.cmap(heat.norm(val))
            color="white" if sum(c*w for c,w in zip(rgba,(.2126,.7152,.0722)))<.43 else "#111111"
            a.text(j,i,f"{val:.2f}"+("*" if cached else ""),ha="center",va="center",color=color)
    a.set_xticks(range(3),CASE_NAMES,rotation=20,ha="right")
    a.set_yticks(range(len(LABELS)),DISPLAY)
    a.axhline(3.5,color="#333333",linewidth=.8)
    a.set_title("A  Valid-solution speedup by holdout",loc="left",fontweight="bold")
    a.set_xlabel("* Reuses another label’s measured batch")
    fig.colorbar(heat,ax=a,label="M0 time / policy time",shrink=.82)
    measured=[r for r in load(data,"holdout_calls") if r["warmup"]=="False"]
    families={"fp64":"o","fixed":"s","size":"^","cost":"D"}
    colors=("#0072B2","#009E73","#D55E00")
    for case,color in zip(CASES,colors):
        for family,marker in families.items():
            sel=[r for r in measured if r["case"]==case and r["family"]==family]
            b.scatter([float(r["valid_seconds"]) for r in sel],[float(r["residual_fraction"]) for r in sel],
                      color=color,marker=marker,alpha=.75,s=27,edgecolors="white",linewidths=.4)
    b.axhline(1,color="#555555",linestyle="--",linewidth=1)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Time to a valid solution (s)")
    b.set_ylabel("Absolute residual / acceptance limit")
    b.set_title("B  Accuracy margin and measured time",loc="left",fontweight="bold")
    handles=[Line2D([],[],linestyle="none",marker="o",color=c,label=n) for n,c in zip(CASE_NAMES,colors)]
    handles += [Line2D([],[],linestyle="none",marker=m,color="#555555",label=f) for f,m in families.items()]
    b.legend(handles=handles,ncols=2,loc="lower right",fontsize=7,frameon=True)
    save(fig,out,"holdout-performance-and-accuracy")


def trajectories(data,out):
    rows=load(data,"slots")
    aggregate={r["label"]:r for r in load(data,"aggregate")}
    fig,axes=plt.subplots(1,3,figsize=(12,3.65),layout="constrained")
    for t,a in zip((1,2),axes):
        for arm,name,color in zip(ARMS,ARM_NAMES,COLORS):
            series=[r for r in rows if r["trajectory"]==str(t) and r["arm"]==arm]
            for row in series:
                if row["development_cost"]:
                    a.scatter(int(row["round"]),float(row["development_cost"]),color=color,
                              marker="*" if row["nominated"]=="True" else "o",
                              s=115 if row["nominated"]=="True" else 32,zorder=3)
            points=[(int(row["round"]),float(row["development_cost"])) for row in series if row["development_cost"]]
            if points:
                a.plot(*zip(*points),color=color,alpha=.45,linewidth=1,label=name)
        a.axhline(1,color="#666666",linewidth=.8,linestyle="--")
        a.set_xticks(range(1,5))
        a.set_xlabel("Proposal slot")
        a.set_title(f"{'A' if t==1 else 'B'}  Development T{t}",loc="left",fontweight="bold")
    axes[0].set_ylabel("Reference-normalized valid-solution cost")
    axes[0].legend(frameon=False,fontsize=7,title="Star = frozen nomination",title_fontsize=7)
    a=axes[2]
    for t,marker in ((1,"o"),(2,"s")):
        ys=[float(aggregate[f"t{t}-{arm}"]["speedup_M0_valid_seconds"]) for arm in ARMS]
        a.plot(range(3),ys,color="#888888",linewidth=.9,marker=marker,label=f"Trajectory {t}")
    a.axhline(1,color="#666666",linewidth=.8,linestyle="--")
    a.set_xticks(range(3),ARM_NAMES,rotation=18,ha="right")
    a.set_ylabel("Holdout speedup relative to M0")
    a.set_title("C  Frozen policies on holdouts",loc="left",fontweight="bold")
    a.legend(frameon=False,fontsize=7)
    save(fig,out,"search-trajectories")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("data",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    matplotlib.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                                "pdf.fonttype":42})
    speed_and_accuracy(args.data,args.output)
    trajectories(args.data,args.output)
