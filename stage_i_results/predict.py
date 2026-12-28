"""Leave-one-family-out developmental replay. Evaluation labels never enter forecasts."""
from collections import defaultdict
import csv
import math
from statistics import median

import numpy as np
from phase3_calibrate import broker as b
from phase3_calibrate.model import Costs, extend, route
from phase3_profile.trace import lines
from phase3_transfer import broker as h
from .audit import OUT, write


def forecast_steps(residual, target, rho):
    """Terminal convergence proxy with guarded finite rates."""
    if not all(math.isfinite(x) for x in (residual,target,rho)) or residual<0 or target<=0 or not 0<rho<1:
        raise ValueError("Invalid finishing forecast")
    return max(1,min(900,math.ceil(math.log(max(residual,target)/target)/-math.log(rho))))


def future_residual(previous,current,interval,horizon,floor):
    if previous<=current or current<=floor:
        return current
    factor=(current/previous)**(1/interval)
    return max(floor,current*factor**horizon)


def family(case):
    return "fashion" if case.startswith("fashion") else case


def training(cases):
    work=defaultdict(list)
    fp64_rates=[]
    for folder in sorted(h.ROOT.glob("batch-*")):
        record=h.read(folder/"result.json")
        job=record["batch"]
        if job["case"] not in cases:
            continue
        for row,history in zip(record["rows"][1:],lines(folder/"screen.jsonl")[1:]):
            if not row["valid"]:
                continue
            work[job["mode"]].append(row["steps64"])
            if job["mode"]!="M0":
                continue
            raw=np.max(history["working_norms"],axis=1)
            if len(raw)>=6 and raw[-1]>0 and raw[2]>raw[-1]:
                fp64_rates.append((raw[-1]/raw[2])**(1/(len(raw)-3)))
    return {mode:median(counts) for mode,counts in work.items()},median(fp64_rates)


def table(name):
    with (OUT/name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def operation(rows,case,name,w=0):
    return median(float(r["wall_seconds"]) for r in rows
                  if r["case"]==case and r["operation"]==name and int(r["width"])==w)


def run():
    operations=table("operations.csv")
    observed=table("calls.csv")
    snapshots=table("snapshots.csv")
    out=[]
    comparison={(r["case"],r["mode"]):r["median_valid_seconds"]
                for r in h.read(h.ROOT/"qualification.json")["results"]}
    for case in b.CASES:
        n,_,is_sparse=h.CASES[case]
        train=[c for c, (_,_,sparse) in h.CASES.items() if sparse==is_sparse and family(c)!=family(case)]
        prior,rho=training(train)
        cast=operation(operations,case,"matrix_cast")
        # Fit the per-step overhead from other same-layout families when Stage I
        # supports one. Otherwise use same-layout Stage H phases with no local
        # operation decomposition. The local probes supply a product lower bound.
        other=[c for c in b.CASES if c in train]
        def prior_step(mode,phase,steps):
            rows=[r for r in observed if r["case"] in other and r["mode"]==mode and r["kind"]=="scored"]
            if rows:
                return median(float(r[phase])/int(r[steps]) for r in rows)
            values=[]
            for folder in h.ROOT.glob("batch-*"):
                record=h.read(folder/"result.json")
                if record["batch"]["case"] not in train or record["batch"]["mode"]!=mode:
                    continue
                for r,t in zip(record["rows"][1:],lines(folder/"screen.jsonl")[1:]):
                    stage=t["stages"][0]["seconds"] if mode=="M0" else t["mixed_s"]
                    values.append(stage/r[steps])
            return median(values)
        high=max(prior_step("M0","finish_s","steps64"),2*operation(operations,case,"product64",13))
        low=max(prior_step("F25","mixed_s","steps_mixed"),2*operation(operations,case,"product32_with_casts",13))
        cost=Costs(high,low,cast,operation(operations,case,"qr_rank",13),
                   operation(operations,case,"monitor_host",8))
        selected,scores=route(cost,prior["M0"],{17:prior["F17"],25:prior["F25"]},memory_ok=True)
        meta=h.read(h.PREP/case/"meta.json")
        target=meta["norm"]*meta["tol"]
        floor=np.finfo(np.float32).eps*meta["norm"]
        def accurate(step):
            return max(float(r["accurate"]) for r in snapshots
                       if r["case"]==case and r["mode"]=="F25" and int(r["step"])==step)
        before=forecast_steps(accurate(17),target,rho)
        after=forecast_steps(future_residual(accurate(10),accurate(17),7,8,floor),target,rho)
        after_observed=forecast_steps(accurate(25),target,rho)
        late=extend(cost,before,after,horizon=8,step=17,reserve=450)
        actual={}
        for mode in ("M0","F17","F25"):
            target_rows=[]
            for folder in h.ROOT.glob("batch-*"):
                rec=h.read(folder/"result.json")
                if (rec["batch"]["case"],rec["batch"]["mode"])==(case,mode):
                    target_rows=[r["steps64"] for r in rec["rows"][1:]]
                    break
            actual[mode]=median(target_rows)
        best=min(("M0","F17","F25","M3d"),key=lambda m:comparison[case,m])
        size="F17" if not is_sparse and n>=4096 else "M0"
        out.append(dict(case=case,training=";".join(train),rho=rho,pre_solve=selected,size=size,best=best,
                        actual_best_valid=comparison[case,best],pre_solve_valid=comparison[case,selected],
                        size_valid=comparison[case,size],m0_prediction=prior["M0"],m0_observed=actual["M0"],
                        forecast17=before,observed17=actual["F17"],forecast25_from17=after,
                        forecast25_at25=after_observed,observed25=actual["F25"],
                        choose25=late,extension_observed25_is_faster=comparison[case,"F25"]<comparison[case,"F17"],
                        mixed_step=cost.mixed_step,fp64_step=cost.fp64_step,monitor=cost.monitor))
    write("predictions.csv",out)


if __name__=="__main__":
    run()
