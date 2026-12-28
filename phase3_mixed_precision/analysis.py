"""Matched analysis. A single invalid measured repetition disqualifies a cell."""
from collections import defaultdict
from statistics import median, geometric_mean
import csv
import time


def cells(rows):
    table=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if not r["warmup"]:
            table[r["n"],tuple(r["gaps"]),r["seed"]][r["mode"]].append(r)
    for (n,gaps,seed),groups in table.items():
        times={m:median(r["valid_seconds"] for r in group) for m,group in groups.items()
               if all(r["valid"] for r in group)}
        for m,group in groups.items():
            yield dict(n=n,g8=gaps[0],g13=gaps[1],seed=seed,mode=m,
                       valid=sum(r["valid"] for r in group),attempts=len(group),
                       median_solver=median(r["solver_seconds"] for r in group),
                       median_total=median(r["total_seconds"] for r in group),
                       valid_time=times.get(m),
                       speedup=times["M0"]/times[m] if {m,"M0"}<=times.keys() else None,
                       profile_ratio=times[m]/min(times.values()) if m in times else float("inf"))


def compare(root,rows):
    data=list(cells(rows))
    with (root/f"paired-{time.time_ns()}.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for mode in sorted({r["mode"] for r in data}):
        group=[r for r in data if r["mode"]==mode]
        ratios=[r["speedup"] for r in group if r["speedup"] is not None]
        print(mode,"paired",len(ratios),"/",len(group),
              "geometric speedup",geometric_mean(ratios) if ratios else "unavailable")
