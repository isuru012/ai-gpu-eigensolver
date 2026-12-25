from dataclasses import asdict
from inspect import getsource
import json
from phase3_calibrate.model import Costs,route
from precision_policy_search import config
from precision_policy_search.policy import Estimate,choose
from amd_rocm.render import render

def profile(data):
    return Estimate(**{**data,"costs":Costs(**data["costs"])}) if data is not None else None


def payload(policy,job,estimate):
    if estimate is not None:
        # The calibration fitter can return NumPy scalars. Generated source
        # must contain language-native literals on every route, including fixed.
        values=asdict(estimate)
        costs=Costs(**{k:float(v) for k,v in values.pop("costs").items()})
        estimate=Estimate(costs,**{k:float(v) for k,v in values.items()})
    raw=json.dumps(policy,sort_keys=True)
    route_mode,source=render(raw,job["n"],job["sparse"],True,estimate)
    trace_mode="BoundedCost" if route_mode=="cost" else route_mode
    # Re-execute the full decision inside every worker solver interval.
    # Route selection during staging serves solely to pin the expected trace.
    suffix="\nfrom dataclasses import dataclass\nfrom math import isfinite\n"
    suffix+="\nFIELDS = "+repr(config.FIELDS)+"\n"
    suffix+="\n".join(getsource(fn) for fn in (config.unique_keys,config.parse,Costs,Estimate,route,choose))
    values=asdict(estimate) if estimate else None
    if values:
        cost=values.pop("costs")
        suffix+=f"\n_policy_calibration = Estimate(Costs(**{cost!r}), **{values!r})\n"
    else:
        suffix+="\n_policy_calibration = None\n"
    suffix+=f"""
_policy_solve = lobpcg
def lobpcg(a, **kwargs):
    selected, _ = choose({raw!r}, a.shape[0], a.is_sparse, True, _policy_calibration)
    if selected != {route_mode!r}:
        raise ValueError('Policy routing disagrees with pinned dispatch')
    return _policy_solve(a, **kwargs)
"""
    source+=suffix.encode("utf-8")
    compile(source,"solver.py","exec")
    return trace_mode,source
