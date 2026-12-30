from statistics import geometric_mean,median


def summarize(records):
    if len(records)!=48:
        raise ValueError("Incomplete confirmation")
    results={}
    for mode in ("M0","F17","M3d"):
        cells={}
        passed=0
        for record in records:
            b=record["batch"]
            if b["mode"]!=mode:
                continue
            rows=[r for r in record["rows"] if not r["warmup"] and r["valid"]]
            passed+=len(rows)
            key=(b["n"],tuple(b["gaps"]),b["seed"])
            if len(rows)==3:
                cells[key]=median(r["valid_seconds"] for r in rows)
        if mode=="M0":
            base=cells
        ratios=[base[k]/cells[k] for k in cells if k in base]
        results[mode]=dict(valid_measured=passed,planned_measured=48,matched=len(ratios),
            conditional_speedup=geometric_mean(ratios) if ratios else None,
            complete_speedup=geometric_mean(ratios) if len(ratios)==16 else None)
    return results
