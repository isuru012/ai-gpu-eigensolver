"""Read archived GPU metrics. No solver, GPU or campaign controller imports."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS = ("maximum_absolute_residual", "maximum_absolute_eigenvalue_error", "orthogonality_error_frobenius")
LIMITS = (1e-7, 1e-5, 1e-8)
FACTORS = [10.0 ** e for e in range(-10, 4)]


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(private, out):
    out.mkdir(parents=True, exist_ok=True)
    main, = private.glob("main-reference-*/frozen-nominations.json")
    main = main.parent
    pilot, = private.glob("runtime-v2-*/mxc-feasibility-*")
    files = []
    for stage, root, pattern in [
        ("main", main, "pair-*/*/proposal-*/attempts.jsonl"),
        ("holdout", main, "final/*/attempts.jsonl"),
        ("main_reference", main, "reproduction/*/attempts.jsonl"),
        ("feasibility", pilot, "*/proposal-*/attempts.jsonl"),
        ("pilot_reference", pilot.parent, "reproduction/*/attempts.jsonl"),
        ("early_reference", private, "reproduction/*/attempts.jsonl"),
    ]:
        files.extend((stage, path) for path in sorted(root.glob(pattern)))
    rows, margins, provenance = [], [], []
    groups = defaultdict(list)
    for stage, path in files:
        source = path.relative_to(private).as_posix()
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        entry = json.loads((path.parent/"manifest.json").read_text())["attempts.jsonl"]
        if sha != entry["sha256"]:
            raise ValueError(source)
        provenance.append(dict(source=source, sha256=sha))
        arm = next((p for p in path.parts if p in ("A","B")), path.parent.name.split("-")[-1] if stage=="holdout" else "reference")
        batch = []
        for line in data.splitlines():
            j = json.loads(line)
            v = j.get("validation", {})
            errors = [v.get(k) for k in KEYS]
            finite = all(x is not None and math.isfinite(x) for x in errors)
            native = j.get("native_count",-1) >= j["k"] if j.get("native_count") is not None else False
            numerical = finite and all(x <= t for x,t in zip(errors,LIMITS))
            accepted = j["status"] == "RETURNED" and numerical and native
            if accepted != j["accepted"]:
                raise ValueError((source,j["id"],"acceptance mismatch"))
            sub = v.get("subspace", {})
            row = dict(stage=stage,arm=arm,source=source,id=j["id"],phase=j["phase"],case=j["case"],
                       status=j["status"],finite=finite,native=native,accepted=accepted,**dict(zip(KEYS,errors)),
                       backward=max((x for x in v.get("backward_errors",[]) if x is not None),default=None),
                       sine=v.get("subspace_sine",sub.get("sin_largest_principal_angle")),
                       gap=v.get("reference_gap_at_k"),norm=v.get("matrix_2_norm"),
                       residual_over_norm=errors[0]/v["matrix_2_norm"] if finite and v.get("matrix_2_norm") else None)
            rows.append(row)
            batch.append(row)
        groups[stage,arm].append(batch)
        m=dict(stage=stage,arm=arm,source=source,planned=len(batch),scored=sum(r["finite"] for r in batch))
        for key,t in zip(KEYS,LIMITS):
            worst=max((r[key] for r in batch if r["finite"]),default=None)
            m[key]=worst
            m[key+"_headroom"]=t-worst if worst is not None else None
            m[key+"_factor"]=t/worst if worst else None
        margins.append(m)
    trajectories=[]
    sweep=[]
    for mode in (*KEYS,"joint"):
        for factor in FACTORS:
            limits=[t*factor if mode in (k,"joint") else t for k,t in zip(KEYS,LIMITS)]
            for (stage,arm), batches in groups.items():
                planned=scored=passed=eligible=0
                for batch in batches:
                    valid=[]
                    for r in batch:
                        valid.append(r["finite"] and r["native"] and r["status"]=="RETURNED" and
                                     all(r[k]<=t for k,t in zip(KEYS,limits)))
                    planned+=len(batch)
                    scored+=sum(r["finite"] for r in batch)
                    passed+=sum(valid)
                    eligible+=bool(batch) and all(valid)
                    if stage=="main":
                        trajectories.append(dict(pair=source_pair(batch[0]["source"]),arm=arm,
                            proposal=Path(batch[0]["source"]).parent.name,mode=mode,factor=factor,
                            accepted=sum(valid),planned=len(batch),all_valid=int(all(valid))))
                sweep.append(dict(mode=mode,factor=factor,stage=stage,arm=arm,planned=planned,scored=scored,
                                  accepted=passed,batches=len(batches),all_valid=eligible,**dict(zip(KEYS,limits))))
    for name,table in [("attempts",rows),("candidate_margins",margins),("sensitivity",sweep),
                       ("trajectory_sensitivity",trajectories),("sources",provenance)]:
        save(out,name,table)
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout="constrained")
    for ax,mode,title in zip(axes.flat,(*KEYS,"joint"),("Residual","Eigenvalue","Orthogonality","All three together")):
        for arm,style in [("A","o-"),("B","x--")]:
            points=[r for r in sweep if (r["stage"],r["arm"],r["mode"])==("main",arm,mode)]
            ax.plot(FACTORS,[r["all_valid"] for r in points],style,label=arm)
        ax.axvline(1,color="grey",linewidth=1)
        ax.set(xscale="log",title=title,ylabel="Fully valid proposals / 30",xlabel="Multiplier of registered limit")
        ax.legend()
    fig.savefig(out/"sensitivity.pdf")
    fig.savefig(out/"sensitivity.png",dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,key,title in zip(axes,("backward","sine"),("Maximum backward error","Largest principal-angle sine")):
        for case in sorted({r["case"] for r in rows if r["stage"] in {"main","holdout"}}):
            xs=sorted(r[key] for r in rows if r["stage"] in {"main","holdout"} and r["case"]==case and r[key] is not None)
            ax.step(xs,[(i+1)/len(xs) for i in range(len(xs))],where="post",label=case)
        ax.set(xscale="log",xlabel=title,ylabel="Fraction of scored calls")
        ax.legend(fontsize=7)
    fig.savefig(out/"diagnostics.pdf")
    plt.close(fig)


def source_pair(path):
    return next(part for part in Path(path).parts if part.startswith("pair-"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private",type=Path,default=Path(r"C:\LOBPCG-Pilot\private"))
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    args=parser.parse_args()
    analyze(args.private,args.out)
