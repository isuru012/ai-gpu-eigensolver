"""Fixture and block summaries from the sanitized audit tables."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage_l_ablation.cloud_audit import write_csv
from stage_n.design import ARMS


def read(path):
    with path.open(newline="",encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def outfig(fig,path):
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=360)
    plt.close(fig)


def analyze(aud,out):
    out.mkdir()
    proposals=read(aud/"proposals.csv")
    calls=read(aud/"calls.csv")
    batches=read(aud/"batches.csv")
    dispatch={r["batch"]:float(r["dispatch_wall_seconds"] or 0) for r in batches}
    accounting=[]
    for arm in ARMS:
        for block in (0,1,2,3):
            subset=[r for r in proposals if r["arm"]==arm and (not block or int(r["block"])==block)]
            counts=Counter(r["status"] for r in subset)
            pattern={f"b{r['block']}-r{r['round']}-{arm}" for r in subset}
            gpu=[r for r in calls if any(r["batch"].startswith(k+"-") for k in pattern)]
            accounting.append(dict(arm=arm,block=block,slots=len(subset),evaluated=counts["ATTEMPTED"],
                duplicates=counts["DUPLICATE"],failed=len(subset)-counts["ATTEMPTED"]-counts["DUPLICATE"],
                unique_ids=len({r["policy"] for r in subset if r["status"]=="ATTEMPTED"}),
                gpu_slots=len(gpu),measured_valid=sum(r["warmup"]=="False" and r["valid"]=="True" for r in gpu),
                inference_seconds=sum(float(r["seconds"] or 0) for r in subset),
                usage_receipts=sum(bool(r.get("input_tokens")) for r in subset),
                **{k:sum(int(r.get(k) or 0) for r in subset) for k in ("input_tokens","cached_input_tokens","output_tokens")},
                dispatch_seconds=sum(dispatch[b] for b in {r["batch"] for r in gpu}),
                solver_seconds=sum(float(r["solver_seconds"] or 0) for r in gpu),
                validation_seconds=sum(float(r.get("validation_seconds") or 0) for r in gpu)))
    write_csv(out/"budget-and-cost.csv",accounting)

    groups=defaultdict(list)
    clocks=("solver_seconds","total_seconds","valid_seconds")
    for r in calls:
        if r["split"]=="holdout" and r["warmup"]=="False":
            identity=r["batch"].removeprefix("final-"+r["fixture"]+"-")
            groups[r["fixture"],identity].append(r)
    cells={}
    for (fixture,identity),rows in sorted(groups.items()):
        v=[r for r in rows if r["valid"]=="True"]
        row=dict(fixture=fixture,identity=identity,policy=rows[0]["policy"],measured=len(rows),valid=len(v),
                 mode="/".join(sorted({r["mode"] for r in v})))
        for key in (*clocks,"residual","backward","eigenvalue","orthogonality","subspace","steps_mixed","steps64","peak_reserved_bytes"):
            samples=[float(r[key]) for r in v if r[key]]
            if len(samples)==2:
                row[key]=median(samples)
                row[key+"_range"]=max(samples)-min(samples)
        cells[fixture,identity]=row
    fixtures=sorted({f for f,_ in cells})
    identities=sorted({i for _,i in cells})
    for (f,i),row in cells.items():
        for k in clocks:
            base=cells[f,"control-M0"].get(k)
            row[k+"_speedup_vs_M0"]=base/row[k] if base and k in row else None
    write_csv(out/"holdout-cells.csv",list(cells.values()))
    grouped=[]
    for i in identities:
        for k in clocks:
            values=[cells[f,i][k+"_speedup_vs_M0"] for f in fixtures if k in cells[f,i]]
            grouped.append(dict(identity=i,clock=k,fixtures=len(values),
                geometric_mean_vs_M0=geometric_mean(values) if values else None,
                full_coverage=len(values)==len(fixtures)))
    write_csv(out/"holdout-aggregate.csv",grouped)

    pairs=[]
    for f in fixtures:
        for b in (1,2,3):
            for comparator in ("runtime_only","deterministic"):
                left,right=(cells[f,f"b{b}-{a}"] for a in ("correctness_aware",comparator))
                for k in clocks:
                    delta=right[k]-left[k]
                    margin=max(left[k+"_range"],right[k+"_range"],.05*min(left[k],right[k]))
                    pairs.append(dict(fixture=f,block=b,comparator=comparator,clock=k,
                        speedup=right[k]/left[k],seconds_saved=delta,margin=margin,
                        classification="benefit" if delta>margin else "adverse" if delta < -margin else "within_margin"))
    write_csv(out/"paired-effects.csv",pairs)
    write_csv(out/"paired-blocks.csv",[
        dict(block=b,comparator=arm,clock=k,
             descriptive_geomean=geometric_mean(r["speedup"] for r in subset),
             benefit=sum(r["classification"]=="benefit" for r in subset),
             adverse=sum(r["classification"]=="adverse" for r in subset))
        for b in (1,2,3) for arm in ("runtime_only","deterministic") for k in clocks
        for subset in [[r for r in pairs if (r["block"],r["comparator"],r["clock"])==(b,arm,k)]]])
    fig,axes=plt.subplots(2,2,figsize=(10,6.2),layout="constrained")
    colors=("#375d80","#928043","#287664")
    for f,ax in zip(fixtures,axes.flat):
        for j,arm in enumerate(ARMS):
            for b in (1,2,3):
                t=cells[f,f"b{b}-{arm}"]
                ax.errorbar(b+(j-1)*.21,t["valid_seconds"],yerr=t["valid_seconds_range"]/2,
                            fmt="o",color=colors[j],capsize=3,label=arm.replace("_"," ") if b==1 else None)
        for control,line in (("M0","--"),("R",":")):
            ax.axhline(cells[f,"control-"+control]["valid_seconds"],ls=line,color=".3",lw=1,label=control)
        ax.set(title=f.removeprefix("n-test-"),xticks=[1,2,3],xlabel="Search block",ylabel="Valid-solution seconds")
    axes[0,0].legend(ncols=2,fontsize=8,frameon=False)
    outfig(fig,out/"holdout-valid-time")
    fig,ax=plt.subplots(figsize=(7,3.6),layout="constrained")
    by_arm=[r for r in accounting if r["block"]==0]
    left=[0]*len(by_arm)
    for k,label,color in (("evaluated","Evaluated","#287664"),("duplicates","Duplicate","#c49e53"),
                          ("failed","Failed receipt","#a8493a")):
        values=[r[k] for r in by_arm]
        ax.barh([a.replace("_"," ") for a in ARMS],values,left=left,label=label,color=color)
        left=[a+b for a,b in zip(left,values)]
    ax.set(xlabel="Proposal slots",xlim=(0,24))
    ax.legend(frameon=False,ncols=3,loc="upper center",bbox_to_anchor=(.5,1.15))
    outfig(fig,out/"usable-budgets")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("aud",type=Path)
    p.add_argument("out",type=Path)
    analyze(**vars(p.parse_args()))
