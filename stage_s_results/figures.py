"""Twelve panels from verified cell medians, no GPU execution."""
from .analyze import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold"})
cells=tables()
big=[c for k,c in cells.items() if k[0]==4096]
blue,red,green,gray="#214969","#bd5018","#087f73","#888da7"
colors={"M0":blue,"F17":red,"F25":green,"M3d":"#7e4092"}
focus=list(colors)
def panel(ax,title,y):
    ax.set_title(title,loc="left",pad=11)
    ax.set_ylabel(y)
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
def page(title,note):
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    fig.suptitle(title,fontweight="bold",x=.08,y=.985,ha="left",fontsize=17)
    fig.text(.08,.937,note,color="#465569")
    fig.legend(handles=[Line2D([],[],color=v,marker="o",label=k) for k,v in colors.items()],
               ncol=4,loc="upper right",frameon=False)
    fig.subplots_adjust(top=.835,hspace=.54,wspace=.27,bottom=.105,left=.09,right=.97)
    return fig,*axs.flat
def save(fig,name):
    for ext in ["pdf","png"]:
        fig.savefig(OUT/(name+"."+ext),dpi=360)
    plt.close(fig)
def ticks(ax):
    ax.set_xticks(range(13),modes,rotation=45,ha="right")
def gaps(ax):
    ax.set_xticks(range(4),["W / W","W / N","N / W","N / N"])
    ax.set_xlabel("Requested / working gap   •   W = 0.1, N = 0.0001")
fig,a,b,c,d=page("Stage S   /   Verified performance","Three measured calls per cell. Panels B–D use 4096 rows. Ranges show observed cells, not confidence intervals.")
panel(a,"A   Speedup by dimension","M0 / method")
for m in modes:
    y=[gm(v[m]["speed_valid_seconds"] for k,v in cells.items() if k[0]==n) for n in sizes]
    a.plot(range(3),y,color=colors.get(m,gray),marker="o",alpha=1 if m in colors else .32,zorder=3 if m in colors else 1)
a.set_xticks(range(3),sizes);a.set_xlabel("Dimension (only 4096 includes narrow gaps)")
panel(b,"B   Valid cost by implementation","Milliseconds")
for i,m in enumerate(modes):
    y=[v[m]["valid_seconds"]*1000 for v in big]
    b.vlines(i,min(y),max(y),color=colors.get(m,gray))
    b.scatter(i,median(y),color=colors.get(m,gray))
ticks(b)
panel(c,"C   Spectral contrasts","Valid milliseconds")
for m in focus:
    c.plot(range(4),np.array([v[m]["valid_seconds"]*1000 for v in big]).reshape(4,2).mean(axis=1),marker="o",color=colors[m])
gaps(c)
panel(d,"D   F25 versus F17 • post hoc","F25 / F17 valid time")
d.axhline(1,color=gray,ls="--")
for i,mark in enumerate(["o","s"]):
    d.scatter(np.arange(4)+.09*(i-.5),[v["F25"]["valid_seconds"]/v["F17"]["valid_seconds"] for v in big[i::2]],
              marker=mark,color=[red,green,red,green],label=f"Seed {181+i}",s=55)
d.legend(frameon=False);gaps(d)
save(fig,"performance")

fig,a,b,c,d=page("Stage S   /   Switching and recovery","4096 rows. Only recorded working residuals are shown. The selected example uses start 181 and a wide requested gap.")
panel(a,"A   Cost of delaying the switch","FP64 finishing steps")
for h,col in [(.1,red),(.0001,green)]:
    for v in big:
        if v["M0"]["g13"]==h:
            a.plot([8,17,25],[v[m]["steps64"] for m in ["F8","F17","F25"]],color=col,alpha=.6,marker="o")
a.set_xlabel("Mixed steps   •   orange wide, teal narrow working gap")
panel(b,"B   Preserving the subspace","Valid milliseconds")
for i,(warm,cold) in enumerate([("F17","Cold17"),("M3b","Cold2")]):
    for v in big:
        b.plot([i*2,i*2+1],[v[warm]["valid_seconds"]*1000,v[cold]["valid_seconds"]*1000],color=[red,blue][i],alpha=.55,marker="o")
b.set_xticks(range(4),["F17","Cold17","M3b","Cold2"])
panel(c,"C   Monitoring frequency","Valid milliseconds")
for m in ("M3a","M3b","M3c","M3d","M3e","M3f","Pair2"):
    c.scatter([v[m]["checks"] for v in big],[1000*v[m]["valid_seconds"] for v in big],label=m,s=22,alpha=.75)
c.set_xlabel("Accurate checks");c.legend(ncol=2,fontsize=8,frameon=False)
panel(d,"D   Residual histories","Maximum working residual")
history=defaultdict(list)
for r in csv.DictReader((OUT/"history.csv").open()):
    if r["call"]=="1":history[int(r["batch"])].append(float(r["max_norm"]))
for v,ls in [(big[0],"-"),(big[2],"--")]:
    for m in ("F17","F25"):
        y=history[v[m]["batch"]]
        d.semilogy(range(1,len(y)+1),y,color=colors[m],ls=ls)
d.set_xlabel("Step   •   solid wide, dashed narrow working gap")
save(fig,"switching")

fig,a,b,c,d=page("Stage S   /   Reliability and dispersion","Panels A–C show the eight 4096 cells per method. Panel D counts each of the twelve screening cells once.")
for ax,title,label,key,mult in [(a,"A   Accuracy versus cost","Maximum residual","residual",1),(b,"B   Memory versus cost","Peak allocated MiB","peak_allocated_bytes",2**-20)]:
    panel(ax,title,label)
    for m in modes:
        ax.scatter([1000*v[m]["valid_seconds"] for v in big],[mult*v[m][key] for v in big],
                   color=colors.get(m,gray),s=19,alpha=.75 if m in colors else .35)
    ax.set_xlabel("Valid milliseconds")
a.set_yscale("log")
panel(c,"C   Within-batch timing range","(Max − min) / median, %")
for i,m in enumerate(modes):
    c.scatter([i]*8,[v[m]["spread"] for v in big],color=colors.get(m,gray),s=14)
ticks(c)
panel(d,"D   Performance profiles","Fraction of cells within factor")
for m in modes:
    x=sorted(v[m]["profile"] for v in cells.values())
    d.step([1]+x+[4],np.arange(14).clip(max=12)/12,where="post",color=colors.get(m,gray),alpha=1 if m in colors else .4)
d.set_xlabel("Factor of fastest valid cell median")
save(fig,"reliability")
