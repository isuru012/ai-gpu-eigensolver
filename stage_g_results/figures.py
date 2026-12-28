"""Stage G descriptive plots from archived-eigenpair audit tables."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/"contrasts.csv").open() as stream:
    contrasts = list(csv.DictReader(stream))
with (HERE/"cells.csv").open() as stream:
    cells = list(csv.DictReader(stream))
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
fig, axes = plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
a,b,c,d = axes.flat
blue, teal, orange = "#315a80","#087f70","#b54e23"
cases = ["wide","local","effective","tail","target","aligned"]
for i, case in enumerate(cases):
    rows = [r for r in contrasts if r["case"]==case]
    for j,r in enumerate(rows):
        x = i + .07*(j-(len(rows)-1)/2)
        color = blue if r["orientation"]=="6501" else teal
        a.vlines(x,float(r["range_low"]),float(r["range_high"]),color=color,alpha=.45)
        a.scatter(x,float(r["f25_over_f17"]),color=color)
        b.scatter(x,float(r["ratio_of_ratios"]),color=color)
for ax in (a,b):
    ax.axhline(1,color="#555555",ls="--",lw=.8)
    ax.set_xticks(range(6),cases,rotation=18)
a.set(title="A   F25 relative to F17",ylabel="Valid-time ratio and observed timing range")
b.set(title="B   Matched intervention contrasts",ylabel="Ratio of ratios vs registered control")
modes = ["F17","F25","M3d"]
for i, mode in enumerate(modes):
    rows = [r for r in cells if r["mode"]==mode]
    low = np.array([float(r["mixed_s"])*1000 for r in rows])
    high = np.array([float(r["high_s"])*1000 for r in rows])
    c.bar(i,median(low),color=teal,label="Mixed" if i==0 else None)
    c.bar(i,median(high),bottom=median(low),color=blue,label="FP64 finishing" if i==0 else None)
    c.scatter([i]*len(rows),low+high,facecolors="none",edgecolors="#222222",alpha=.45,s=20)
c.set_xticks(range(3),modes)
c.set(title="C   Mixed and FP64 phase costs",ylabel="Milliseconds")
c.legend(frameon=False)
for mode,color in zip(["M0",*modes],["#555555",blue,orange,teal]):
    rows = [r for r in cells if r["mode"]==mode]
    d.scatter([float(r["valid_seconds"])*1000 for r in rows],
              [float(r["residual"]) for r in rows],label=mode,color=color,alpha=.65)
d.axhline(1e-7,color="#555555",ls="--",lw=.8,label="Acceptance limit")
d.set(title="D   Accuracy and time to a valid solution",xlabel="Milliseconds",ylabel="Maximum absolute residual",yscale="log")
d.legend(frameon=False,ncol=2,fontsize=8)
fig.suptitle("Stage G · Precision switching under controlled spectral changes",fontweight="bold",ha="left",x=.02)
fig.savefig(HERE/"stage-g.pdf")
fig.savefig(HERE/"stage-g.png",dpi=360)
