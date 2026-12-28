"""Summarize completed Phase 2 batches; keep missing and numerically invalid calls."""
import csv
from collections import defaultdict
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2.run import ROOT, read


def write(name, rows):
    with (ROOT/name).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def report():
    rows=[]
    for path in sorted(ROOT.glob("batch-*/result.json")):
        batch=read(path)
        for r in batch["rows"]:
            family,exponent=batch["batch"]["cell"].split("_")
            rows.append(dict(batch["batch"],**{"family":family,"scale":2.0**int(exponent)},**r))
    write("calls.csv",rows)
    groups=defaultdict(list)
    for r in rows:
        if r["stage"]=="benchmark" and r["phase"]=="measured":
            groups[r["family"],r["scale"],r["seed"],r["name"]].append(r)
    summary=[]
    for (family,scale,seed,name),g in groups.items():
        valid=[r for r in g if r.get("valid")]
        s=dict(family=family,scale=scale,seed=seed,name=name,planned=len(g),valid=len(valid),
               native=sum(bool(r.get("native")) for r in g),absolute=sum(bool(r.get("absolute_pass")) for r in g))
        for metric in ("iterations","residual","angle","backward","solver_seconds","total_seconds","relative_eigen_error","orth","gap"):
            vals=[r[metric] for r in g if metric in r]
            s[metric]=median(vals) if vals else None
        s["valid_cost"]=median(r["charged_solution_seconds"] for r in valid) if valid else None
        summary.append(s)
    if not summary:
        return
    write("cells.csv",summary)
    by={(s["family"],s["scale"],s["seed"],s["name"]):s for s in summary}
    paired=[]
    for (family,scale,seed,name),a in by.items():
        if not name.endswith("-A"):
            continue
        b=by[family,scale,seed,name[:-1]+"B"]
        ref=by[family,scale,seed,"baseline"]
        ok=all(s["valid"]==s["planned"] for s in (a,b,ref))
        paired.append(dict(pair=name[:-2],family=family,scale=scale,seed=seed,
            valid_A=a["valid"],valid_B=b["valid"],common_valid=ok,
            speedup_A=ref["valid_cost"]/a["valid_cost"] if ok else None,
            speedup_B=ref["valid_cost"]/b["valid_cost"] if ok else None,
            B_minus_A_seconds=b["valid_cost"]-a["valid_cost"] if ok else None))
    write("paired.csv",paired)
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    for ax,(x,y) in zip(axes.flat,[("scale","residual"),("scale","backward"),("gap","angle"),
                                    ("gap","iterations"),("valid_cost","valid"),("scale","relative_eigen_error")]):
        for name in sorted({s["name"] for s in summary}):
            points=[s for s in summary if s["name"]==name and s.get(x) is not None and s.get(y) is not None]
            if x=="gap":
                points=[dict(s,gap=s["gap"]/s["scale"]) for s in points if s["family"]!="separated"]
            ax.scatter([s[x] for s in points],[s[y] for s in points],s=15,alpha=.65,label=name)
        ax.set(xlabel="gap / scale" if x=="gap" else x,ylabel=y,xscale="log")
        if y not in ("valid","iterations"):
            ax.set_yscale("log")
    axes.flat[-1].legend(fontsize=7)
    fig.savefig(ROOT/"robustness.pdf")
    plt.close(fig)


if __name__=="__main__":
    report()
