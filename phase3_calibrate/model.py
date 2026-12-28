"""Bounded scheduling model. Inputs are measured costs and online work estimates."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Costs:
    fp64_step: float
    mixed_step: float
    cast: float
    repair: float
    monitor: float
    margin: float = 0.0

    def __post_init__(self):
        values = (self.fp64_step,self.mixed_step,self.cast,self.repair,self.monitor,self.margin)
        if not all(isfinite(x) and x>=0 for x in values) or min(self.fp64_step,self.mixed_step)<=0:
            raise ValueError("Invalid calibration")


def route(costs, baseline_steps, finishing_steps, *, memory_ok):
    """Rank FP64 and fixed choices using externally predicted, pre-solve work."""
    if not isfinite(baseline_steps) or baseline_steps<=0:
        raise ValueError("Invalid baseline work estimate")
    scores = {"M0": baseline_steps*costs.fp64_step}
    if memory_ok:
        for mixed,finish in finishing_steps.items():
            if mixed not in (17,25) or not isfinite(finish) or finish<1:
                raise ValueError("Invalid fixed-switch work estimate")
            scores[f"F{mixed}"]=(costs.cast+mixed*costs.mixed_step+costs.repair+
                                 finish*costs.fp64_step+costs.margin)
    return min(scores,key=scores.get),scores


def extend(costs, current_steps, later_steps, *, horizon, step, reserve):
    """Compare the avoided FP64 work to additional mixed work and the next check."""
    if (horizon<=0 or step+horizon>reserve or
            not all(isfinite(x) and x>=0 for x in (current_steps,later_steps))):
        return False
    return ((current_steps-later_steps)*costs.fp64_step >
            horizon*costs.mixed_step+costs.monitor+costs.margin)
