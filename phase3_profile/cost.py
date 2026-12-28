"""Descriptive device model, not production speedups."""
from statistics import median
from collections import defaultdict


def cost(result):
    profile=result["profile"]
    row=result["rows"][1]
    t=profile["device_exclusive_us"]
    high=profile["inclusive_host_us"].get("P.finish",0)
    return dict(n=result["batch"]["n"],mode=result["batch"]["mode"],
        valid=row["valid"],span_us=profile["solve_span_us"],
        allocated=row["peak_allocated_bytes"],reserved=row["peak_reserved_bytes"],
        finish_inclusive_host_us=high,launch_host_us=profile["host_api_us"].get("launch",0),
        sync_host_us=profile["host_api_us"].get("sync",0),**t)


def match(group):
    reference=group["M0"]
    pool=defaultdict(list)
    def key(p):
        return tuple(map(tuple,p["shapes"])),tuple(map(tuple,p["strides"]))
    for p in reference["profile"]["operator_rows"]:
        pool[key(p)].append(p["us"])
    for mode,result in group.items():
        if mode=="M0":
            continue
        products=result["profile"]["operator_rows"]
        low=[p for p in products if p["output"]=="torch.float32"]
        pairs=[(median(pool[key(p)]),p["us"]) for p in low if pool[key(p)]]
        d=result["profile"]["device_exclusive_us"]
        model=sum(d.values())-d["uncovered"]
        eligible=d.get("product32",0)
        monitor=d.get("monitor",0)
        yield dict(mode=mode,matched=len(pairs),low=len(low),
            comparison_us=sum(x-y for x,y in pairs),
            device_active_us=model,ideal_free_low=model/(model-eligible) if model>eligible else None,
            ideal_free_checks=model/(model-monitor) if model>monitor else None,
            matched_median_ratio=median(x/y for x,y in pairs) if pairs else None)
