"""Same-fixture accounting using archived phase medians and finishing labels."""
import csv

from stage_h_results.audit import OUT, write
from phase3_calibrate.model import Costs, route


def run():
    with (OUT/"cells.csv").open() as stream:
        rows={(r["case"],r["mode"]):r for r in csv.DictReader(stream)}
    comparison=[]
    for case in dict.fromkeys(k[0] for k in rows):
        m0,f17,f25=(rows[case,m] for m in ("M0","F17","F25"))
        baseline=float(m0["steps64"])
        # Matrix conversion is included in the in-phase slope here. Stage I
        # measures a separate cast instead of assigning an unsupported value.
        high=float(m0["finish_seconds"])/baseline
        low=float(f25["mixed_seconds"])/float(f25["steps_mixed"])
        repair=float(f25["repair_seconds"])
        result,prediction=route(Costs(high,low,0,repair,0),baseline,
                       {17:float(f17["steps64"]),25:float(f25["steps64"])},memory_ok=True)
        size="F17" if case=="fashion8192" else "M0"
        best=min((k[1] for k in rows if k[0]==case),key=lambda m:float(rows[case,m]["valid_seconds"]))
        comparison.append(dict(case=case,model=result,size=size,retrospective=best,
                               solver_prediction=prediction[result],solver_observed=rows[case,result]["solver_seconds"],
                               valid_model=rows[case,result]["valid_seconds"],valid_size=rows[case,size]["valid_seconds"]))
    write("cost_replay.csv",comparison)


if __name__=="__main__":
    run()
