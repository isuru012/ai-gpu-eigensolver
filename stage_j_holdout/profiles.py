"""Build immutable development-only Stage J calibration and holdout commitments."""
from dataclasses import asdict
import json
from pathlib import Path
from statistics import geometric_mean
import sys

from phase3_calibrate.model import Costs
from precision_policy_search import experiment as e
from precision_policy_search.policy import Estimate,choose
from stage_i_results.predict import OUT, table,training,operation

h=e.stage_i.h
HERE=Path(__file__).parent
RECEIPT=HERE/"readiness.json"


def estimates():
    forecasts={r["case"]:r for r in table("predictions.csv")}
    ops=table("operations.csv")
    result={}
    for case in e.DEVELOPMENT:
        row=forecasts[case]
        work,rho=training(row["training"].split(";"))
        result[case]=Estimate(Costs(float(row["fp64_step"]),float(row["mixed_step"]),
                     operation(ops,case,"matrix_cast"),operation(ops,case,"qr_rank",13),
                     operation(ops,case,"monitor_host",8)),work["M0"],work["F17"],work["F25"],rho)
    return result


def predicted_scores(profile):
    result={}
    for config in e.deterministic_candidates():
        encoded=json.dumps(config,sort_keys=True)
        ratios=[]
        for case,estimate in profile.items():
            n,_,sparse=h.CASES[case]
            mode,_=choose(encoded,n,sparse,True,estimate)
            c=estimate.costs
            base=estimate.baseline_steps*c.fp64_step
            if mode=="M0":
                total=base
            else:
                step=int(mode[1:]) if mode.startswith("F") else 17
                fraction=max(0,min(1,(step-17)/8))
                work=(1-fraction)*estimate.finish17+fraction*estimate.finish25
                if step<17:
                    # Conservative untreated work proxy for an earlier switch.
                    work=estimate.finish17+(17-step)
                total=c.cast+step*c.mixed_step+c.repair+work*c.fp64_step
                if mode=="cost":
                    total+=(step//config["cadence"]+1)*c.monitor
                    total+=config["margin_percent"]*work*c.fp64_step/100
            ratios.append(total/base)
        result[encoded]=geometric_mean(ratios)
    return result


def readiness():
    if h.digest(e.DESIGN)!=e.DIGEST.read_text().strip() or h.read(e.DESIGN)["live_enabled"]:
        raise ValueError("Expected the immutable Stage J offline design")
    profile=estimates()
    scores=predicted_scores(profile)
    return dict(design=h.digest(e.DESIGN),holdout_commitment=h.digest(e.HOLDOUT/"seal.json"),
                sources={str(p.relative_to(h.REPO)):h.digest(p) for p in
                         [*HERE.glob("*.py"),HERE/"Start.ps1",h.REPO/"STAGE_J_OFFLINE_READINESS.md"]},
                calibration={case:asdict(value) for case,value in profile.items()},
                calibration_data={name:h.digest(OUT/name) for name in ("operations.csv","predictions.csv","calls.csv")},
                deterministic={str(t):e.deterministic_queue(scores,t) for t in e.TRAJECTORIES},
                cost_proxy_scores=scores,live_enabled=False)


def run(action):
    data=readiness()
    if action=="register":
        h.save(RECEIPT,data)
    elif action=="plan":
        if h.read(RECEIPT)!=data:
            raise ValueError("Stage J readiness record changed")
    else:
        raise ValueError("Only offline registration and plan are supported")
    print("Offline readiness",h.digest(RECEIPT))
    print("Holdout commitment",data["holdout_commitment"])
    print("Two trajectories, three arms, 24 slots and at most 420 solver calls")
    print("Live campaign launch disabled. Protected proposal and worker orchestration require verification.")


if __name__=="__main__":
    run(sys.argv[1])
