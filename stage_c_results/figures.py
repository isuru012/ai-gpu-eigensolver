"""Figures from audited tables, with descriptive ranges and matched coverage."""
import csv
from pathlib import Path
from statistics import geometric_mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
s = list(csv.DictReader((HERE.parent / "stage_s_results/cells.csv").open()))
c = list(csv.DictReader((HERE / "cells.csv").open()))
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
colors = {"F17": "#a43f21", "M3d": "#326486"}
a, b, d, e = axs.flat
for mode, color in colors.items():
    for rows, name, marker in [(s, "Screen", "o"), (c, "Confirmation", "s")]:
        speed = [[float(r["speed_valid_seconds"]) for r in rows if int(r["n"]) == n and
                  r["mode"] == mode and float(r["g8"]) == float(r["g13"]) == .1] for n in (2048,4096)]
        x = np.arange(2) + (-.06 if rows is s else .06)
        a.plot(x, [geometric_mean(v) for v in speed], marker=marker, color=color,
               ls="--" if rows is s else "-", label=f"{mode} · {name}")
        a.vlines(x, [min(v) for v in speed], [max(v) for v in speed], color=color, alpha=.55)
    for i, n in enumerate((2048,4096)):
        rows = [r for r in c if int(r["n"]) == n and r["mode"] == mode]
        b.scatter(np.full(len(rows),i+(-.07 if mode=="F17" else .07)), 
                  [float(r["speed_valid_seconds"]) for r in rows], color=color, alpha=.65)
        d.scatter([int(float(r["steps_mixed"])) for r in rows],
                  [float(r["steps64"]) for r in rows], marker="o" if i==0 else "s",
                  color=color, alpha=.5, label=f"{mode} · {n}")
for i,n in enumerate((2048,4096)):
    for j,m in enumerate(("M0","F17","M3d")):
        rows = [r for r in c if int(r["n"])==n and r["mode"]==m]
        vals = [1000*float(r["valid_seconds"]) for r in rows]
        e.scatter([3*i+j]*len(vals),vals,color=colors.get(m,"#444444"),alpha=.65)
for ax in (a,b):
    ax.set_xticks([0,1],["2048","4096"])
    ax.axhline(1,color="#666666",lw=.8)
    ax.set_ylabel("M0 / method valid time")
a.set_title("A   Like-for-like spectral coverage (wide / wide)", loc="left")
a.legend(frameon=False, fontsize=8)
b.set_title("B   Confirmation across all four spectra", loc="left")
d.set(title="C   Confirmation switching and finishing", xlabel="Mixed iterations", ylabel="FP64 finishing iterations")
d.legend(frameon=False, fontsize=8)
e.set(title="D   Confirmation valid times by cell", ylabel="Milliseconds")
e.set_xticks(range(6),["2048\nM0","2048\nF17","2048\nM3d","4096\nM0","4096\nF17","4096\nM3d"])
fig.savefig(HERE/"confirmation.pdf")
fig.savefig(HERE/"confirmation.png",dpi=360)
