"""Stage N's bounded policy grammar, shared schedule and feedback contract."""
import json
import math
from statistics import geometric_mean, median

from precision_policy_search.config import unique_keys
from stage_k.common import require
from stage_m.policy import payload

ARMS = ("deterministic", "runtime_only", "correctness_aware")
CONTROLS = ("M0", "F17", "F25", "K", "R")
FIXED = ("M0", "F8", "F17", "F25", "K", "R")
ADAPTIVE = tuple(f"M-{cadence}-{margin}" for cadence in (5,10) for margin in (0,10,25))
MENU = FIXED + ADAPTIVE
CALL_LIMIT = 690

DEV = (
    (("n-dev-d1", "dense", (2048,), 61001, 61101),
     ("n-dev-a1", "anisotropic", (43, 61), 61002, 61102)),
    (("n-dev-d2", "dense", (4096,), 61003, 61103),
     ("n-dev-t1", "layered", (65, 73), 61004, 61104)),
    (("n-dev-d3", "dense", (4096,), 61005, 61105),
     ("n-dev-t2", "layered", (69, 77), 61006, 61106)),
)
HOLDOUT = (
    ("n-test-d1", "dense", (2048,), 62001, 62101),
    ("n-test-d2", "dense", (8192,), 62002, 62102),
    ("n-test-a1", "anisotropic", (55, 75), 62003, 62103),
    ("n-test-t1", "layered", (75, 91), 62004, 62104),
)


def schedule():
    return [dict(block=b, round=r, arm=ARMS[(b+r-2+offset)%3])
            for b in range(1,4) for r in range(1,9) for offset in range(3)]


def parse(raw):
    if not isinstance(raw,str) or len(raw)>256:
        raise ValueError("malformed_response")
    obj=json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(obj,dict) or set(obj)!={"id"} or type(obj["id"]) is not str:
        raise ValueError("malformed_response")
    if obj["id"] not in MENU:
        raise ValueError("invalid_configuration")
    return obj["id"]


def deterministic():
    # Coverage first, then increasingly conservative costs and cadence.
    # Frozen before development results. All options also exist in the AI menu.
    return ("R","F17","F25","K","M-5-0","M-10-0","M-5-10","M-10-25")


def render(label, meta, cost, fitted):
    require(label in MENU,"Unregistered policy")
    if label=="F8":
        from stage_l.run import source
        return source(label,meta,None)
    if label in ("R",*ADAPTIVE) and meta["family"] not in fitted:
        return payload("M0",meta,True,cost,{})
    if label in FIXED:
        return payload(label,meta,True,cost,fitted)
    mode, code = payload("M",meta,True,cost,fitted)
    if mode=="M0":
        return mode, code
    _,cadence,margin=label.split("-")
    text=code.decode("utf8")
    replaces={
        "due=step%5==0":f"due=step%{cadence}==0",
        "step + 5 > 450":f"step + {cadence} > 450",
        "900 - step - 5":f"900 - step - {cadence}",
        "(math.log(x)-math.log(y))/5":f"(math.log(x)-math.log(y))/{cadence}",
        " > 5*cost[\"mixed\"] + cost[\"monitor\"]":
            f" > ({cadence}*cost['mixed'] + cost['monitor'])*(1+{margin}/100)",
    }
    for old,new in replaces.items():
        require(text.count(old)==1, "Pinned forecast landmark changed")
        text=text.replace(old,new)
    compile(text,"solver.py","exec")
    return mode,text.encode("utf8")


def packet(arm, result):
    common={"proposal":result["policy"], "disposition":result["status"], "calls":[]}
    for workload, rows in result["evaluations"].items():
        for row in rows:
            if row.get("call")==0:
                continue
            item=dict(workload=workload, **{k:row.get(k) for k in
                ("call","execution","solver_seconds","total_seconds")})
            if arm=="correctness_aware":
                item["numerical"]={k:row.get(k) for k in
                    ("valid","native_count","iterations","gates","residual","backward","eigenvalue",
                     "orthogonality","subspace","margin","steps_mixed","steps64",
                     "switch_reason","fp64_history","forecasts","mode")}
            common["calls"].append(item)
    return common


def valid_time(rows):
    measured=[r for r in rows if r.get("call") in (1,2)]
    if len(measured)!=2 or not all(r.get("valid") is True and type(r.get("valid_seconds")) in (float,int)
                                   and math.isfinite(r["valid_seconds"]) and r["valid_seconds"]>0
                                   for r in measured):
        return None
    return median(r["valid_seconds"] for r in measured)


def nominate(candidates,references):
    scored=[]
    for r in candidates:
        if not references or set(r["evaluations"])!=set(references):
            continue
        times={key:valid_time(rows) for key,rows in r["evaluations"].items()}
        if any(v is None for v in (*times.values(),*references.values())):
            continue
        ratio=geometric_mean(times[k]/references[k] for k in times)
        scored.append((ratio,r["round"],r["policy"]))
    if scored:
        value,round_id,policy=min(scored)
        return dict(policy=policy,round=round_id,score=value)
    return dict(policy="M0",round=None,score=None)


