"""Bounded Stage M cost and forecasting adapters."""
import math


from stage_k.common import require
from stage_l.run import source


def fit(groups):
    pools = {}
    for family in ("dense", "anisotropic", "layered"):
        cells = [v for v in groups.values() if v["family"] == family]
        require(cells, "Development workload coverage")
        rows = [v for cell in cells for key in ("M0", "F17") for v in cell[key]]
        usable = all(len(cell[key]) == 2 and all(r["status"] == "VALID" for r in cell[key])
                     for cell in cells for key in ("M0", "F17"))
        usable = usable and all(r["switch"] == 17 for cell in cells for r in cell["F17"])
        mixed = usable and all(max(r["valid_seconds"] for r in cell["F17"]) <
                               min(r["valid_seconds"] for r in cell["M0"]) for cell in cells)
        pools[family] = dict(enter_mixed=bool(mixed),
            finish17=max((r["finish"] for cell in cells for r in cell["F17"] if "finish" in r), default=None),
            baseline=max((r["iterations"] for r in rows if r["label"] == "M0" and "iterations" in r), default=None))
    return pools


# Inject this function into the same generated payload that K uses. It sees
# only past/current independently recomputed FP64 residual vectors.
def extend_m(cost, old, new, step, target, records=None):
    if step + 5 > 450 or not all(math.isfinite(v) and v > 0 for v in (*old, *new, target)):
        return False
    cap = 900 - step - 5
    prior_rate = -math.log(cost["rho"]) * min(1., cost["historical_finish17"] / max(1, cost["finish17"]))
    rates = [min(prior_rate, (math.log(x)-math.log(y))/5) for x,y in zip(old,new)]
    def estimate(values):
        return min(cap, max(0 if v <= target else cap if r <= 0 else
                            min(cap, math.ceil(math.log(v/target)/r)) for v,r in zip(values,rates)))
    now = estimate(new)
    after = estimate([y * min(1., y/x) for x,y in zip(old,new)])
    decision = (now-after)*cost["fp64"] > 5*cost["mixed"] + cost["monitor"]
    if records is not None:
        records.append(dict(step=step, fp64_now=now, fp64_after_next=after, continue_mixed=decision))
    return decision


def payload(label, meta, eligible, frozen, fitted):
    if label in ("M0", "F17", "F25", "K"):
        if label.startswith("F") and not eligible:
            raise MemoryError("Fixed-switch control cannot fit")
        return source(label, meta, None, eligible, frozen if label == "K" else None)
    config = fitted[meta["family"]]
    if not eligible or not config["enter_mixed"]:
        return source("M0", meta, None)
    if label == "R":
        return source("F17", meta, None)
    import inspect
    require(label == "M", "Unregistered method")
    mode, code = source("K", meta, None, True, frozen)
    require(mode == "M3d", "Frozen local K payload unavailable")
    modified = dict(frozen, finish17=config["finish17"], historical_finish17=frozen["finish17"])
    code += ("\n"+inspect.getsource(extend_m)+"\nextend = extend_m\nK_COST = "+repr(modified)+"\n").encode()
    compile(code, "solver.py", "exec")
    return mode, code


