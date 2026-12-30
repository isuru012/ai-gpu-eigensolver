import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot(out,rows):
    names=["M0","F17","F25","size","K-local","K-cloud"]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for ax,stage,title in zip(axs[:2],("matched8192","fresh16384"),("A  Matched 8192","B  Fresh 16384")):
        cells={r["method"]:r for r in rows if r["stage"]==stage}
        x=np.arange(len(names))
        for i,(clock,label) in enumerate(zip(("solver_seconds","total_seconds","valid_seconds"),("Solver","Upload–return","Valid solution"))):
            ax.bar(x+(i-1)*.25,[cells[n][clock] or np.nan for n in names],width=.24,label=label)
        ax.set_xticks(x,names,rotation=30,ha="right")
        ax.set_ylabel("Median seconds")
        ax.set_title(title,loc="left")
    axs[0].legend(frameon=False,fontsize=8)
    for method,style in (("M0","o-"),("F17","s-")):
        v=[next(r for r in rows if r["stage"]==s and r["method"]==method) for s in ("q512","q8192","q16384")]
        axs[2].loglog([512,8192,16384],[i["solver_seconds"] for i in v],style,label=method)
    axs[2].set_title("C  Qualification scaling",loc="left")
    axs[2].set_xlabel("Dimension (varying fixtures)")
    axs[2].set_ylabel("Median solver seconds")
    axs[2].legend(frameon=False)
    for ext in ("png","pdf"): fig.savefig(out/f"cloud-comparison.{ext}",dpi=360)
