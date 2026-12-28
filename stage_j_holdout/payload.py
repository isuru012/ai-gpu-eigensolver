"""Offline Stage J payload renderer. Only the trusted host supplies calibration."""
from dataclasses import asdict
from inspect import getsource

from phase3_transfer import broker as h
from phase3_calibrate.model import Costs, extend
from precision_policy_search.policy import Estimate,choose,should_continue


_MONITOR_CADENCE = "        due=fixed is None and step%period==0"
_MONITOR_HISTORY = "            history.append((step,high,gap))"
_BINDING = "\nlobpcg=screen(lobpcg,'M0')"


def replace_once(source, old, new):
    if source.count(old)!=1:
        raise ValueError("Pinned mixed wrapper landmark changed")
    return source.replace(old,new,1)


def render(text, n, sparse, memory_ok, calibration=None):
    mode,options=choose(text,n,sparse,memory_ok,calibration)
    if mode!="cost":
        output=h.staged(mode)
        compile(output,"solver.py","exec")
        return mode,output
    source=h.staged("M0").decode("utf-8")
    # Extend the trusted wrapper at two reviewed monitor sites. No user or
    # agent-provided source is interpolated. The decoder supplies typed values.
    source=replace_once(source,_MONITOR_CADENCE,_MONITOR_CADENCE+'''
        if policy == "BoundedCost":
            due = step % policy_options["cadence"] == 0''')
    source=replace_once(source,_MONITOR_HISTORY,_MONITOR_HISTORY+'''
            if policy == "BoundedCost":
                previous = state.get("analysis")
                count = w.ivars["converged_count"]
                current = high.tolist()
                state["analysis"] = (step, count, current)
                if previous is not None and not reason:
                    old_step, old_count, old = previous
                    scale = float(w.fvars["A_norm"])
                    if count != old_count or not should_continue(
                            policy_options, policy_estimate, step, old_step, old, current,
                            float(tol)*scale, float(torch.finfo(torch.float32).eps)*scale,
                            reserve=niter//2):
                        reason = "cost"
                # Avoid carrying the previous check into restart exports.
                if reason or count>=k or step>=niter//2:
                    state.pop("analysis",None)''')
    if not source.rstrip().endswith(_BINDING.strip()):
        raise ValueError("Pinned Stage S binding changed")
    source=source[:source.rfind(_BINDING)]
    values=asdict(calibration)
    cost=values.pop("costs")
    source += "\nfrom dataclasses import dataclass\nfrom math import ceil, isfinite, log\n"
    source += "\n".join(getsource(fn) for fn in (Costs,Estimate,extend,should_continue))
    source += f"\npolicy_options = {options!r}\npolicy_estimate = Estimate(Costs(**{cost!r}), **{values!r})\n"
    source += "\nPOLICIES.add('BoundedCost')\nlobpcg=screen(lobpcg,'BoundedCost')\n"
    output=source.encode("utf-8")
    compile(output,"solver.py","exec")
    return mode,output
