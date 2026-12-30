"""Generate fixture-level descriptive estimates and publication figures."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage_l_ablation.cloud_audit import write_csv

METHODS=("M0","F17","F25","K","R","M")
CLOCKS=("solver_seconds","total_seconds","valid_seconds")


def read(path):
    with path.open(newline="",encoding="utf8") as file:
        return list(csv.DictReader(file))


def save_figure(figure,prefix):
    for extension in (".pdf",".png"):
        figure.savefig(prefix.with_suffix(extension),dpi=360)
    plt.close(figure)


def analyze(audit,out):
    out.mkdir()
    cases={}
    groups=defaultdict(list)
    held=[r for r in read(audit/"calls.csv") if r["split"]=="holdout"]
    for r in held:
        if r["warmup"]=="False":
            groups[r["fixture"],r["label"]].append(r)
    for (fixture,label),rows in groups.items():
        valid=[r for r in rows if r["status"]=="VALID"]
        cell=dict(fixture=fixture,family=rows[0]["family"],label=label,planned=len(rows),valid=len(valid),
                  mode="/".join(sorted({r["mode"] for r in valid})),
                  trigger="/".join(sorted({r["trigger"] or "none" for r in valid})))
        for key in (*CLOCKS,"validation_seconds","switch","finish","iterations","checks","forecast_error",
                    "mixed_s","repair_s","high_s","peak_reserved","peak_allocated","maximum_absolute_residual",
                    "maximum_absolute_eigenvalue_error","orthogonality_error_frobenius","max_backward","subspace_sine"):
            vals=[float(r[key]) for r in valid if r[key]!=""]
            if vals:
                cell[key]=median(vals)
                cell[key+"_min"]=min(vals)
                cell[key+"_max"]=max(vals)
        cases[fixture,label]=cell
    write_csv(out/"holdout-cells.csv",list(cases.values()))
    fixtures=list(dict.fromkeys(f for f,_ in cases))
    pairs=[]
    for f in fixtures:
        for left,right in (("M","R"),("R","F17"),("M","K"),("M","M0"),("M","F25"),("K","M0")):
            x,y=cases[f,left],cases[f,right]
            for key in CLOCKS:
                record=dict(fixture=f,family=x["family"],candidate=left,control=right,clock=key,
                            candidate_mode=x["mode"],control_mode=y["mode"])
                if x["valid"]==y["valid"]==2:
                    margin=max(x[key+"_max"]-x[key+"_min"],y[key+"_max"]-y[key+"_min"],.05*min(x[key],y[key]))
                    delta=y[key]-x[key]
                    record.update(speedup=y[key]/x[key],seconds_saved=delta,margin_seconds=margin,
                                  outcome="benefit" if delta>margin else "adverse" if delta < -margin else "inconclusive")
                pairs.append(record)
    write_csv(out/"paired-effects.csv",pairs)
    fig,axes=plt.subplots(2,2,figsize=(9.2,6),layout="constrained")
    for f,ax in zip(fixtures,axes.flat):
        for i,label in enumerate(METHODS):
            cell=cases[f,label]
            if cell["valid"]==2:
                y=cell["valid_seconds"]
                ax.errorbar(i,y,yerr=[[y-cell["valid_seconds_min"]],[cell["valid_seconds_max"]-y]],
                            fmt="o",capsize=4,color="#a84224" if label=="M" else "#15527f")
        ax.set_title(f.removeprefix("m-test-"))
        ax.set_xticks(range(len(METHODS)),METHODS)
        ax.set_ylabel("Time to a valid solution (s)")
    save_figure(fig,out/"holdout-valid-times")
    checkpoints=[r for r in read(audit/"fp64-checkpoints.csv") if r["fixture"]=="m-test-dense-b"
                 and r["label"]=="M" and r["call"]=="1"]
    fc=[r for r in read(audit/"forecasts.csv") if r["fixture"]=="m-test-dense-b"
        and r["label"] in ("M","K") and r["call"]=="1"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for k in range(1,9):
        ax.semilogy([int(r["step"]) for r in checkpoints],[float(r[f"fp64_residual_{k}"]) for r in checkpoints],
                    marker=".",lw=1,label=str(k))
    ax.legend(title="Tracked column",ncols=2,frameon=False,fontsize=8)
    ax.set(xlabel="Mixed-phase step",ylabel="Recomputed FP64 residual norm",title="A  M checkpoint residuals")
    for label,col in (("K","#15527f"),("M","#a84224")):
        rs=[r for r in fc if r["label"]==label]
        bx.semilogy([int(r["step"]) for r in rs],[max(1,int(r["fp64_now"])) for r in rs],
                    marker="o",color=col,label=label)
    bx.scatter([35],[12],marker="D",color="#111",label="Observed at switch")
    bx.set(xlabel="Mixed-phase step",ylabel="FP64 finishing steps",title="B  Forecasts on the 8192 dense fixture")
    bx.legend(frameon=False)
    save_figure(fig,out/"dense-forecast")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("audit","out"):
        parser.add_argument(arg,type=Path)
    analyze(**vars(parser.parse_args()))
