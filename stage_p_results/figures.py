"""Two four-panel diagnostic figures. Never import the GPU engine."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).parent
rows=list(csv.DictReader((root/"summary.csv").open()))
modes=["M0","M3a","M3b","F17"]
colors=["#32476a","#bd5526","#107b77","#795598"]
sizes=["512","2048","4096"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.titleweight":"bold","axes.titlepad":11})
def col(k):
    return np.array([float(r.get(k) or 0) for r in rows]).reshape(3,4)


def panel(ax,title,label):
    ax.set_title(title,loc="left")
    ax.set_ylabel(label)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)


def bars(ax,y):
    for i,c in enumerate(colors):
        ax.bar(np.arange(3)+(i-1.5)*.19,y[:,i],.18,color=c,label=modes[i])
    ax.set_xticks(range(3),sizes)


def save(fig,name,title):
    fig.suptitle(title,x=.08,y=.983,ha="left",fontsize=16,fontweight="bold")
    fig.text(.08,.933,"RTX 3060 Ti    /    one instrumented solve per method and size    /    no timing inference",color="#475569")
    fig.subplots_adjust(left=.085,right=.975,top=.82,bottom=.09,hspace=.52,wspace=.28)
    for ext in ["png","pdf"]:
        fig.savefig(root/(name+"."+ext),dpi=350)
    plt.close(fig)


fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12,8.6))
panel(a,"A   Recorded solve span","Milliseconds")
bars(a,col("span"))
fig.legend(*a.get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.99),ncol=4,frameon=False)
panel(b,"B   Matched FP64 / FP32 cost","Kernel cost ratio")
for i in [1,2,3]:
    x=np.arange(3)+(i-2)*.12
    b.scatter(x,col("ratio")[:,i],color=colors[i],s=38)
    b.scatter(x,col("weighted")[:,i],facecolors="none",edgecolors=colors[i],marker="s",s=50)
b.set_xticks(range(3),sizes)
b.text(.02,.94,"● median ratio    □ ratio of sums",transform=b.transAxes,va="top")
b.set_ylim(0,34)
panel(c,"C   Accurate monitoring","Device milliseconds")
for i in [1,2]:
    c.scatter(col("checks")[:,i],col("monitor")[:,i],c=colors[i],s=45)
    for x,y,n in zip(col("checks")[:,i],col("monitor")[:,i],sizes):
        c.annotate(n,(x,y),xytext=(6,1),textcoords="offset points",fontsize=9)
c.set(xlim=(7,22),ylim=(-6,105),xlabel="Checks per solve (M3a and M3b)")
panel(d,"D   Peak allocated memory","MiB")
bars(d,col("allocated"))
d.set_xlabel("Matrix dimension")
save(fig,"profile","Stage P   /   Size and precision")
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12,8.6))
panel(a,"A   4096 solve decomposition","Milliseconds")
base=np.zeros(4)
for name,values,color in [
    ("Products",col("product64")+col("product32"),"#32476a"),
    ("Monitoring",col("monitor"),"#bd5526"),("Finish*",col("finish"),"#107b77"),
    ("Other GPU",col("active")-col("product32")-col("product64")-col("monitor")-col("finish"),"#977ab0"),
    ("Uncovered",col("uncovered"),"#cdd6df")]:
    a.bar(modes,values[2],bottom=base,label=name,color=color)
    base+=values[2]
a.set_ylim(0,590)
a.legend(frameon=False,fontsize=8,loc="upper right",ncol=3)
a.set_xlabel("*Excludes separately attributed nested operations",fontsize=9)
panel(b,"B   Synchronization within solve","Milliseconds")
bars(b,col("wait"))
for i in range(4):
    b.scatter(np.arange(3)+(i-1.5)*.19,col("idle_wait")[:,i],marker="_",color="black",s=70)
b.text(.02,.92,"Black tick = waits outside GPU activity",transform=b.transAxes)
panel(c,"C   Mixed steps and FP64 suffix","Iterations")
bars(c,col("switch")+col("finish_steps"))
for i in range(4):
    c.bar(np.arange(3)+(i-1.5)*.19,col("switch")[:,i],.18,color="#b5c8dd")
c.set_xlabel("Light blue = mixed prefix")
panel(d,"D   Opportunity relative to M0","M0 minus method (ms)")
bars(d,col("active")[:,[0]]-col("active"))
for i in (1,2,3):
    d.scatter(np.arange(3)+(i-1.5)*.19,(col("span")[:,0]-col("span")[:,i]),marker="D",s=20,c="black")
d.axhline(0,color="black",lw=.7)
d.set_xlabel("Bars = device activity difference, diamonds = span difference",fontsize=9)
fig.legend(*b.get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.99),ncol=4,frameon=False)
save(fig,"attribution","Stage P   /   Where time went")
