"""Read verified Stage I data and evaluate a same-fixture model replay."""
import csv
from statistics import median
from pathlib import Path

from phase3_calibrate import broker as b
from phase3_calibrate.model import Costs, route, extend
from phase3_transfer import broker as h
from phase3_profile.trace import lines

OUT = Path(__file__).parent/"derived"


def export(name, rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    b.run("verify")
    OUT.mkdir(exist_ok=True)
    stage_h={(r["case"],r["mode"]):r for r in h.read(h.ROOT/"qualification.json")["results"]}
    reports={}
    ops,phases,trends=[],[],[]
    for i,job in enumerate(b.schedule()):
        folder=b.ROOT/f"batch-{i:03}"
        report=h.read(folder/"calibration.json")
        rows=h.read(folder/"result.json")["rows"]
        trace=lines(folder/"screen.jsonl")
        measured=list(zip(rows[1:],trace[1:]))
        reports[job["case"],job["mode"]]=(report,measured)
        for point in report["trace"]:
            for col,(ritz,working,accurate) in enumerate(zip(point["ritz"],point["working"],point["accurate"])):
                trends.append(dict(case=job["case"], mode=job["mode"], step=point["step"], column=col,
                                   ritz=ritz, working=working, accurate=accurate,
                                   remaining_fp64_median=median(row["steps64"] for row,_ in measured)))
        if report["microbench"]:
            for row in report["microbench"]["rows"]:
                for index,s in enumerate(row["samples"]):
                    ops.append(dict(case=job["case"],operation=row["operation"],width=row["width"],repeat=index,**s))
        for row,t in measured:
            phases.append(dict(case=job["case"],mode=job["mode"],call=row["id"],valid=row["valid"],
                               steps_mixed=row["steps_mixed"],steps64=row["steps64"],
                               mixed_seconds=t.get("mixed_s",0),repair_seconds=t.get("repair_s",0),
                               high_seconds=t["high_s"] if "high_s" in t else t["stages"][0]["seconds"]))
    comparisons=[]
    for case in b.CASES:
        report,low=reports[case,"F25"]
        _,high=reports[case,"M0"]
        def op(name):
            return median(row["wall_seconds"] for row in ops if row["case"]==case and row["operation"]==name)
        # Same-fixture accounting. Fit per-step and cold-start overhead from Stage I.
        # Stage H F17/F25 trace counts are explanatory labels, not deployment inputs.
        cast=op("matrix_cast")
        c_low=median(max(t["mixed_s"]-cast,1e-9)/r["steps_mixed"] for r,t in low)
        c_high=median(t["stages"][0]["seconds"]/r["steps64"] for r,t in high)
        cost=Costs(c_high,c_low,cast,median(t["repair_s"] for _,t in low),op("monitor_host"))
        finishing={mode:median(row["steps64"] for row in _stage_h_rows(case,f"F{mode}")) for mode in (17,25)}
        baseline=median(row["steps64"] for row in _stage_h_rows(case,"M0"))
        prediction,scores=route(cost,baseline,finishing,memory_ok=True)
        n,_,sparse_input=h.CASES[case]
        size="F17" if n>=4096 and not sparse_input else "M0"
        observed={m:stage_h[case,m]["median_valid_seconds"] for m in ("M0","F17","F25","M3d")}
        eligible={m:v for m,v in observed.items() if v is not None}
        best=min(eligible,key=eligible.get) if eligible else None
        for label,method in (("same_fixture_model",prediction),("size",size),("M0","M0"),
                             ("F17","F17"),("F25","F25"),("M3d","M3d"),("retrospective",best)):
            comparisons.append(dict(case=case,policy=label,method=method,observed_h_valid=observed.get(method),
                                    predicted_solver_seconds=scores.get(method),fp64_step=c_high,mixed_step=c_low,
                                    matrix_cast=cast,monitor=cost.monitor,
                                    extension17_to25=extend(cost,finishing[17],finishing[25],horizon=8,step=17,reserve=450)))
    export("operations.csv",ops)
    export("phases.csv",phases)
    if trends:
        export("trends.csv",trends)
    export("model_comparison.csv",comparisons)


def _stage_h_rows(case,mode):
    for path in sorted(h.ROOT.glob("batch-*/result.json")):
        record=h.read(path)
        if (record["batch"]["case"],record["batch"]["mode"])==(case,mode):
            return [r for r in record["rows"] if not r["warmup"]]
    raise ValueError("Missing Stage H batch")


if __name__=="__main__":
    run()
