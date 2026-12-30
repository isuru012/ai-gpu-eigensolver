"""Stage I figure sheet with diagnostic and scored panels kept separate."""
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .predict import table
from .audit import OUT

p=table("operations.csv")
calls=table("calls.csv")
forecasts=table("predictions.csv")
cases=["fashion2048","fashion8192","grid48x60","thermal1"]
names=["Fashion 2048","Fashion 8192","48×60 grid","thermal1"]
plt.rcParams.update({"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axs=plt.subplots(2,2,figsize=(11.8,8.8),layout="constrained")
a,b,c,d=axs.flat
for j,(op,color,label) in enumerate([
      ("product64","#345a83","FP64"),("product32","#138175","FP32"),
      ("product32_with_casts","#a64e20","FP32 + casts")]):
    for i,case in enumerate(cases):
        times=[float(r["wall_seconds"])*1000 for r in p if r["case"]==case and r["operation"]==op and r["width"]=="13"]
        x=i+(j-1)*.22
        a.vlines(x,min(times),max(times),color=color)
        a.scatter(x,median(times),color=color,label=label if i==0 else None)
for j,(op,color,label) in enumerate([
      ("monitor_device","#345a83","Device result"),("monitor_host","#a64e20","Host scalar"),
      ("idle_sync","#138175","Idle sync")]):
    for i,case in enumerate(cases):
        times=[float(r["wall_seconds"])*1000 for r in p if r["case"]==case and r["operation"]==op]
        x=i+(j-1)*.22
        b.vlines(x,min(times),max(times),color=color)
        b.scatter(x,median(times),color=color,label=label if i==0 else None)
for ax,title in [(a,"A   Diagnostic products, width 13"),(b,"B   Diagnostic monitoring and synchronization")]:
    ax.set(yscale="log",ylabel="Synchronized milliseconds per operation")
    ax.set_title(title,loc="left",fontweight="bold")
    ax.legend(frameon=False,fontsize=9)
for i,case in enumerate(cases):
    for m,x in [("M0",i-.17),("F25",i+.17)]:
        rows=[r for r in calls if r["case"]==case and r["mode"]==m and r["kind"]=="scored"]
        base=0
        for k,color,label in [("mixed_s","#138175","Mixed"),("repair_s","#a64e20","Repair"),
                              ("finish_s","#345a83","FP64")]:
            value=1000*median(float(r[k]) for r in rows)
            c.bar(x,value,bottom=base,width=.28,color=color,label=label if i==0 and m=="F25" else None)
            base+=value
    row=next(r for r in forecasts if r["case"]==case)
    for j,(pred,truth,label,color) in enumerate([
        ("forecast17","observed17","Switch at 17","#345a83"),
        ("forecast25_from17","observed25","Forecast at 17, switch at 25","#a64e20")]):
        observed=float(row[truth])
        estimate=float(row[pred])
        d.scatter(i+(j-.5)*.25,estimate-observed,color=color,label=label if i==0 else None,s=38)
c.set(yscale="log",ylabel="Milliseconds")
c.set_title("C   Ordinary solve phases (M0 left, F25 right)",loc="left",fontweight="bold")
c.legend(frameon=False,ncol=3,fontsize=9)
d.axhline(0,color="#555555",lw=.8)
d.set_ylabel("Predicted minus observed FP64 finishing steps")
d.set_title("D   Leave-family-out prediction errors",loc="left",fontweight="bold")
d.legend(frameon=False,fontsize=8)
for ax in axs.flat:
    ax.set_xticks(range(4),names,rotation=15)
fig.suptitle("Stage I · Precision costs and finishing-work forecasts",
             x=.03,ha="left",fontweight="bold")
fig.savefig(OUT/"stage-i.pdf")
fig.savefig(OUT/"stage-i.png",dpi=360)
