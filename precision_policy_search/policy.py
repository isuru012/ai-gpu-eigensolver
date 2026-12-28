"""Trusted offline decoder and decision function for the registered JSON menu."""
from dataclasses import dataclass
from math import ceil, isfinite, log

from phase3_calibrate.model import Costs, extend, route
from .config import parse


@dataclass(frozen=True)
class Estimate:
    costs: Costs
    baseline_steps: float
    finish17: float
    finish25: float
    rho64: float

    def __post_init__(self):
        if not 0<self.rho64<1 or not all(isfinite(v) and v>=1 for v in
                                        (self.baseline_steps,self.finish17,self.finish25)):
            raise ValueError("Invalid frozen work calibration")


def choose(text, n, sparse, memory_ok, calibration=None):
    """Return an auditable route before a solve. Calibration is trusted input."""
    options = parse(text)
    family = options["family"]
    if not memory_ok or family=="fp64":
        return "M0",None
    if family=="fixed":
        return f"F{options['step']}",None
    if family=="size":
        return ("F17" if not sparse and n>=4096 else "M0"),None
    if calibration is None:
        return "M0",None
    candidate,_=route(calibration.costs,calibration.baseline_steps,
                      {17:calibration.finish17,25:calibration.finish25},memory_ok=True)
    return ("cost",options) if candidate!="M0" else ("M0",None)


def should_continue(options, calibration, step, previous_step, previous, current, target, floor,
                    reserve=450):
    """Use aligned current and past accurate residuals at a charged check."""
    horizon=options["horizon"]
    if step+horizon>reserve or step-previous_step!=options["cadence"] or not current:
        return False
    if len(current)!=len(previous) or not all(isfinite(v) and v>0 for v in (*previous,*current,target,floor)):
        return False
    floor*=options["floor_multiplier"]
    if not isfinite(floor):
        return False
    predicted=[]
    for p,c in zip(previous,current):
        projected=max(floor,c*(c/p)**(horizon/(step-previous_step))) if p>c>floor else c
        predicted.append(min(c,projected))
    def work(values):
        count=ceil((log(max(values))-log(target))/-log(calibration.rho64))
        return max(0,min(reserve,count))
    costs=calibration.costs
    margin=options["margin_percent"]/100*(work(current)*costs.fp64_step)
    adjusted=Costs(costs.fp64_step,costs.mixed_step,costs.cast,costs.repair,costs.monitor,
                   costs.margin+margin)
    return extend(adjusted,work(current),work(predicted),horizon=horizon,step=step,reserve=reserve)
