"""Complete-case matched screen. No hidden confirmation data."""
from statistics import median,geometric_mean
from collections import defaultdict


def nominate(records):
    groups=defaultdict(dict)
    for r in records:
        b=r["batch"]
        cell=(b["n"],tuple(b["gaps"]),b["seed"],b["orientation"])
        values=[x["valid_seconds"] for x in r["rows"] if not x["warmup"] and x["valid"]]
        groups[cell][b["mode"]]=median(values) if len(values)==3 else None
    if len(groups)!=12 or any(not g.get("M0") or len(g)!=13 for g in groups.values()):
        return {"blocked":"Incomplete or invalid reference"}
    scores={}
    for m in sorted(next(iter(groups.values()))):
        if all(g[m] for g in groups.values()):
            by_size=[geometric_mean(g[m]/g["M0"] for cell,g in groups.items() if cell[0]==n)
                     for n in (512,2048,4096)]
            scores[m]=geometric_mean(by_size)
    def winner(names):
        return min((m for m in names if m in scores),key=lambda m:(scores[m],m),default=None)
    return dict(ratios=scores,fixed=winner(["F8","F17","F25"]),
                monitored=winner(["M3"+c for c in "abcdef"]+["Pair2"]))
