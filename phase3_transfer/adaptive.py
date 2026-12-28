"""Proposed per-column cost-aware policy. Offline only."""
from math import ceil, isfinite, log


def decide(history, floors, targets, *, rho64, low_cost, high_cost, monitor_cost,
           step, reserve, horizon=3):
    """Compare costs at a sampled decision point, using online residual estimates.

    Vector columns must already be matched across snapshots by the caller.
    Stabilized or locked pairs belong in history if their accuracy is still uncertain.
    Missing calibration or unusable inputs favor FP64.
    """
    if not 0 < rho64 < 1 or step + horizon > reserve or horizon < 1 or len(history) != 4:
        return "switch"
    costs = (low_cost, high_cost, monitor_cost)
    if not all(isfinite(c) and c > 0 for c in costs):
        return "switch"
    if not floors or len(floors) != len(targets) or any(len(row) != len(floors) for row in history):
        return "switch"
    before, after = [], []
    for column, floor, target in zip(zip(*history), floors, targets):
        if not all(isfinite(x) and x > 0 for x in (*column, floor, target)):
            return "switch"
        now = column[-1]
        rate = (now / column[0]) ** (1/3)
        reliable_trend = all(a > b for a, b in zip(column, column[1:])) and now > floor
        future = min(now, max(floor, now * rate**horizon)) if reliable_trend else now
        before.append(max(0, ceil((log(now)-log(target)) / -log(rho64))))
        after.append(max(0, ceil((log(future)-log(target)) / -log(rho64))))
    if (max(before)-max(after))*high_cost > horizon*low_cost+monitor_cost:
        return "continue"
    return "switch"
