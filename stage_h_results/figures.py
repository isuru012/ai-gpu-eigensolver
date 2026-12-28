"""Stage H figures. Repeats describe machine dispersion on each fixed fixture."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).parent
with (HERE/"cells.csv").open() as stream:
    cells=list(csv.DictReader(stream))
with (HERE/"speedups.csv").open() as stream:
    scores=list(csv.DictReader(stream))
order=["fashion2048","fashion8192","grid48x60","thermal1","controlled512"]
names=["Fashion 2048","Fashion 8192","48×60 grid","thermal1","Clustered 512"]
methods=["M0","F17","F25","M3d"]
colors=["#555962","#0b7291","#a55b16","#745193"]
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(2,2,figsize=(12,8.6),layout="constrained")
a,b,c,d=ax.flat
policies=methods+["size","retrospective"]
matrix=np.array([[next(float(r["valid_seconds"]) for r in scores if r["case"]==case and r["policy"]==p)
                  for p in policies] for case in order])
image=a.imshow(matrix,aspect="auto",cmap="RdBu",vmin=.55,vmax=1.85)
for i,row in enumerate(matrix):
    for j,x in enumerate(row):
        a.text(j,i,f"{x:.2f}×",ha="center",va="center",fontsize=9,
               color="white" if x<.68 or x>1.66 else "#151515")
a.set_xticks(range(6),methods+["Size rule","Best observed"],rotation=23)
a.set_yticks(range(5),names)
a.set_title("A   Speedup to a validated solution",loc="left")
fig.colorbar(image,ax=a,label="M0 / policy")
for j,(m,color) in enumerate(zip(methods,colors)):
    rows=[next(r for r in cells if r["case"]==case and r["mode"]==m) for case in order]
    x=np.arange(5)+(j-1.5)*.17
    t=np.array([float(r["valid_seconds"])*1000 for r in rows])
    b.vlines(x,[float(r["valid_min"])*1000 for r in rows],[float(r["valid_max"])*1000 for r in rows],
             color=color,lw=1)
    b.scatter(x,t,color=color,label=m,s=25)
    c.bar(x,[float(r["steps_mixed"]) for r in rows],width=.155,color=color,alpha=.38)
    c.bar(x,[float(r["steps64"]) for r in rows],width=.155,color=color,
          bottom=[float(r["steps_mixed"]) for r in rows])
    d.scatter(t,[float(r["residual"]) for r in rows],color=color,label=m,s=33)
for axis in (b,c):
    axis.set_xticks(np.arange(5),names,rotation=21)
b.set(yscale="log",ylabel="Milliseconds")
b.set_title("B   Valid median and observed repeat range",loc="left")
b.legend(frameon=False,ncol=4,fontsize=8)
c.set_ylabel("Median iterations")
c.set_title("C   Mixed phase (light) and FP64 phase (solid)",loc="left")
d.axhline(1e-7,color="#333333",ls="--",lw=1)
d.set(xscale="log",yscale="log",xlabel="Valid median (ms)",ylabel="Maximum absolute residual")
d.set_title("D   Numerical accuracy and valid time",loc="left")
fig.suptitle("Stage H · Mixed precision across dense, sparse and real-data workloads",
             ha="left",x=.03,fontweight="bold")
fig.text(.03,.003,"Fashion 2048 M0 uses archived GPU clocks and CPU revalidation time from recovery.",fontsize=9)
fig.savefig(HERE/"stage-h.pdf")
fig.savefig(HERE/"stage-h.png",dpi=360)
