"""Fixture-paired summaries and figures for the completed Stage L addendum."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage_k.model import forecast
from stage_l_ablation.cloud_audit import write_csv


def rows(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def measured(records):
    return [r for r in records if r["warmup"] == "False" and r.get("status", "VALID") == "VALID"]


def render(folder, local, out):
    out.mkdir()
    clocks = ("solver_seconds", "total_seconds", "valid_seconds")
    cost = rows(local / "calls.csv") + rows(folder / "cloud-cost.csv")
    cells = defaultdict(list)
    for r in measured(cost):
        cells[r["gpu"], r["fixture"], r["label"].removeprefix("cost-only-")].append(r)
    table = []
    for (gpu, fixture, donor), rs in cells.items():
        if len(rs) != 3:
            continue
        summary = dict(gpu=gpu, fixture=fixture, donor=donor)
        for k in (*clocks, "iterations", "switch", "finish"):
            v = [float(r[k]) for r in rs if r[k]]
            if v:
                summary[k] = median(v)
                summary[k + "_range"] = max(v) - min(v)
        summary["mode"] = "/".join(sorted({r["mode"] for r in rs}))
        table.append(summary)
    write_csv(out / "cost-cells.csv", table)
    lookup = {(r["gpu"], r["fixture"], r["donor"]): r for r in table}
    contrasts = (("size-3060ti","3060ti-2048","3060ti-8192"),
                 ("size-3090","3090-2048","3090-8192"),
                 ("gpu-2048","3060ti-2048","3090-2048"),
                 ("gpu-8192","3060ti-8192","3090-8192"))
    paired, groups = [], defaultdict(list)
    for gpu, fixture in sorted({key[:2] for key in lookup}):
        for label, a, b in contrasts:
            if (gpu,fixture,a) not in lookup or (gpu,fixture,b) not in lookup:
                continue
            x,y = (lookup[gpu,fixture,key] for key in (a,b))
            layout = "grid" if fixture.startswith("grid") else "dense"
            for clock in clocks:
                ratio = x[clock] / y[clock]
                paired.append(dict(gpu=gpu, fixture=fixture, layout=layout, contrast=label, clock=clock, ratio=ratio))
                groups[gpu,layout,label,clock].append(ratio)
    write_csv(out / "cost-pairs.csv", paired)
    write_csv(out / "cost-effects.csv", [dict(gpu=g,layout=l,contrast=c,clock=t,n=len(v),
        geomean=geometric_mean(v), minimum=min(v), maximum=max(v)) for (g,l,c,t),v in groups.items()])

    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for gpu, ax in zip(("3060ti","3090"),axes):
        for i,(label,_,_) in enumerate(contrasts):
            ps = [r for r in paired if r["gpu"] == gpu and r["contrast"] == label and r["clock"] == "valid_seconds"]
            for j,layout in enumerate(("dense","grid")):
                ax.scatter([i+(j-.5)*.2]*sum(p["layout"]==layout for p in ps),
                           [p["ratio"] for p in ps if p["layout"]==layout],
                           marker=("o","^")[j], color=("#1565a0","#b04a21")[j],
                           label=layout if i==0 else None, alpha=.8)
        ax.axhline(1,ls="--",color=".4")
        ax.set_xticks(range(4), [c[0] for c in contrasts], rotation=18)
        ax.set_title("RTX " + ("3060 Ti" if gpu=="3060ti" else gpu))
        ax.legend(frameon=False)
    axes[0].set_ylabel("Paired median valid-time ratio")
    export(fig, out / "cost-contrasts")

    sparse = measured(rows(folder / "cloud-sparse.csv"))
    histories = defaultdict(list)
    for r in measured(rows(folder / "cloud-sparse-working-residuals.csv")):
        histories[r["fixture"],r["label"],r["call"]].append(r)
    norms = {"sparse-dev":7.9935552391653255,"sparse-check":7.997447043099491}
    proxy, groups = [], defaultdict(list)
    for r in sparse:
        key = (r["fixture"],r["label"],r["call"])
        groups[key[:2]].append(r)
        switch = int(r["switch"])
        h = histories[key]
        if switch >= 6 and int(h[switch-1]["tracker_sample"])==switch:
            fields = [f"r{i}" for i in range(1,9)]
            old = [float(h[switch-6][f]) for f in fields]
            new = [float(h[switch-1][f]) for f in fields]
            pred = forecast(old,new,5,5e-9*norms[key[0]],.6147580148959619,900-switch)
            proxy.append(dict(fixture=key[0], label=key[1], call=key[2], switch=switch,
                              observed=int(r["finish"]), predicted=pred, error=pred-int(r["finish"]),
                              signal="working-residual proxy"))
    write_csv(out / "sparse-proxy-forecasts.csv", proxy)
    summary=[]
    for (fixture,label), rs in groups.items():
        cell = dict(fixture=fixture,label=label,n=len(rs))
        for key in (*clocks,"switch","finish","iterations","mixed_s","repair_s","high_s","checks",
                    "maximum_absolute_residual","peak_reserved"):
            vals=[float(r[key]) for r in rs if r[key]]
            if vals:
                cell[key]=median(vals)
                cell[key+"_min"],cell[key+"_max"]=min(vals),max(vals)
        summary.append(cell)
    write_csv(out / "sparse-cells.csv", summary)
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    order=("M0","F8","F17","F25")
    for ax,fixture in zip(axes,norms):
        for label in order:
            h=histories[fixture,label,"2"]
            ax.semilogy([int(r["tracker_sample"]) for r in h],[float(r["max_norm"]) for r in h],
                        label=label,linewidth=1.2)
        ax.legend(frameon=False)
        ax.set_title(fixture)
        ax.set_xlabel("Tracker sample (working residual)")
    axes[0].set_ylabel("Maximum working residual norm")
    export(fig,out/"sparse-trajectories")


def export(fig, prefix):
    for ext in ("pdf","png"):
        fig.savefig(prefix.with_suffix("."+ext), dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for arg in ("folder","local","out"):
        parser.add_argument(arg,type=Path)
    render(**vars(parser.parse_args()))
