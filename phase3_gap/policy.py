"""CPU-testable research proposal. This policy is absent from the GPU schedule."""
from math import ceil, isfinite, log


def projected_gaps(ritz, locked, requested, width):
    """Return local and effective spacing when the active projection supports both."""
    target, last, extra = requested - 1 - locked, width - 1 - locked, width - locked
    if not 0 <= target <= last < extra < len(ritz):
        return None
    values = ritz[target:extra+1]
    if not all(isfinite(x) for x in values) or any(a > b for a, b in zip(values, values[1:])):
        return None
    return ritz[extra] - ritz[last], ritz[extra] - ritz[target]


def continue_mixed(residuals, *, floor, native_proxy, rho64, mixed_cost, fp64_cost,
                   monitoring_cost, horizon, step, reserve):
    """Compare predicted costs at the next check, using only online information.

    Costs and the estimated FP64 contraction must be calibrated on separate
    development data. Native proxy is an online residual scale, not an acceptance gate.
    Missing or unusable evidence favors a switch at the decision point.
    """
    if step + horizon > reserve or horizon < 1 or len(residuals) < 4:
        return False
    history = residuals[-4:]
    inputs = (*history, floor, native_proxy, rho64, mixed_cost, fp64_cost, monitoring_cost)
    if not all(isfinite(x) and x > 0 for x in inputs) or not 0 < rho64 < 1:
        return False
    if any(b >= a for a, b in zip(history, history[1:])) or history[-1] <= floor:
        return False
    rate = (history[-1] / history[0]) ** (1/3)
    now = history[-1]
    later = max(floor, now * rate**horizon)

    def finish(residual):
        return max(0, ceil((log(residual) - log(native_proxy)) / -log(rho64)))

    return (finish(now) - finish(later)) * fp64_cost > horizon * mixed_cost + monitoring_cost
