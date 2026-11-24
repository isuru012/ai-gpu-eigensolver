"""Revalidate historical dense study, preserving full attempt records and lineage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import statistics as stats

from gpu_application.fixtures import digest
from gpu_application.run import verify
from gpu_baseline.common import read_json, write_json

ROOT = Path("artifacts")
CAMPAIGNS = ("20261124-175120-c89692f5bfe749659220531f2b711115",
             "20261124-181824-bb620f623c774920adbe69f9fac41855")
ORIGINAL = "fashion2048-f7db3112ea03462f9d126743fffc4f92"
RECOVERY = "fashion2048-recovery-b5cee6a8e61a442f80068893d1cfc589"
CANDIDATES = ("dense-reference", "dense-width125", "dense-reference-padded", "dense-width200")


def historical():
    for index,name in enumerate(CAMPAIGNS,1):
        parent = ROOT/"gpu-application-dense"/name
        child = ROOT/"gpu-application-dense-continuations"/name
        for directory in sorted(parent.iterdir()):
            if (directory/"manifest.json").is_file():
                yield f"C{index}", dir_kind(directory), name, directory
        yield f"C{index}", "holdout", name, child
    for kind,name in (("original",ORIGINAL),("recovery",RECOVERY)):
        yield kind, kind, name, ROOT/"gpu-application"/name


def dir_kind(directory):
    return "blocked-holdout" if directory.name=="fashion8192" else "development"


def summary(rows):
    group = defaultdict(list)
    for r in rows:
        if r["phase"]=="measurement" and r["stage"] in ("confirm","heldout"):
            group[r["campaign"],r["workload"]["id"],r["candidate"]["id"],r["seed"]].append(r)
    result = []
    for (campaign,case,candidate,seed), attempts in sorted(group.items()):
        valid = [a for a in attempts if a["status"]=="VALID"]
        values = [a["time_to_valid_solution_seconds"] for a in valid]
        base = {a["repeat"]:a["time_to_valid_solution_seconds"]
                for a in group[campaign,case,"dense-reference",seed] if a["status"]=="VALID"}
        paired = [base[a["repeat"]]/a["time_to_valid_solution_seconds"] for a in valid if a["repeat"] in base]
        median = stats.median(values) if values else None
        result.append(dict(campaign=campaign,case=case,candidate=candidate,seed=seed,
                           attempts=len(attempts), valid=len(valid), seconds=values, median=median,
                           mad=stats.median(abs(v-median) for v in values) if values else None,
                           min=min(values,default=None), max=max(values,default=None),
                           paired_speedup_median=stats.median(paired) if paired else None,
                           paired_count=len(paired),
                           ranges={key:[min(a[key] for a in valid),max(a[key] for a in valid)] if valid else None
                                   for key in ("iterations","solver_wall_seconds","maximum_absolute_residual",
                                               "maximum_absolute_eigenvalue_error","orthogonality_error_frobenius",
                                               "subspace_sine","peak_allocated_bytes","peak_reserved_bytes")},
                           maximum_backward_error=max((max(a["backward_errors"]) for a in valid),default=None)))
    return result


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#555555","#0072B2","#D55E00","#009E73")
    fig, axes = plt.subplots(2,3,figsize=(11,5.8),layout="constrained")
    for (campaign,case), ax in zip(((c,w) for c in ("C1","C2") for w in
                                     ("fashion2048","fashion4096","fashion8192")),axes.flat):
        for i,(candidate,color) in enumerate(zip(CANDIDATES,colors)):
            groups = [g for g in rows if (g["campaign"],g["case"],g["candidate"])==(campaign,case,candidate)]
            for j,g in enumerate(groups):
                x = i + (j-0.5)*0.24
                ax.scatter([x+(k-1)*0.025 for k in range(len(g["seconds"]))],g["seconds"],
                           marker=("o","^")[j],color=color,s=23)
                if g["median"] is not None:
                    ax.plot([x-.07,x+.07],[g["median"]]*2,color="#222222",lw=1.1)
        ax.set(title=f"{campaign} · Fashion {case[7:]}",xticks=range(4),xticklabels=("8","10","13","16"))
        ax.grid(axis="y",alpha=.25)
        ax.set_ylim(bottom=0)
    fig.supxlabel("Block width (circles and triangles denote the two seeds)")
    fig.supylabel("Time to valid solution (s)")
    for suffix in ("svg","pdf","png"):
        fig.savefig(output/f"dense-timing.{suffix}",dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11,3.5), layout="constrained")
    for panel, (case, ax) in enumerate(zip(("fashion2048","fashion4096","fashion8192"),axes)):
        for i,(candidate,color) in enumerate(zip(CANDIDATES,colors)):
            for g in rows:
                if g["case"]!=case or g["candidate"]!=candidate or not g["valid"]:
                    continue
                iterations = g["ranges"]["iterations"][1]
                residual = g["ranges"]["maximum_absolute_residual"][1]
                ax.scatter(iterations, residual, color=color, marker="o" if g["campaign"]=="C1" else "x",
                           label=str((8,10,13,16)[i]), s=30)
        ax.axhline(1e-7, color="#555555", linestyle="--", linewidth=1)
        ax.set(title=f"Fashion {case[7:]}",xlabel="Iterations (max per seed)",yscale="log")
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        legend = dict(zip(labels,handles))
        ax.legend(legend.values(),legend.keys(),title="Width",fontsize=8,loc="lower right")
        if panel==0:
            ax.set_ylabel("Maximum absolute residual per seed")
    fig.supxlabel("Circle: C1 · cross: C2 · dashed: acceptance limit")
    for suffix in ("svg","pdf","png"):
        fig.savefig(output/f"dense-convergence.{suffix}",dpi=300)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backup",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows, provenance = [], []
    for label,kind,identity,path in historical():
        run=read_json(path/"run.json")
        verify(path,run["spec"])
        manifest=read_json(path/"manifest.json")
        for line in (path/"attempts.jsonl").read_text(encoding="utf-8").splitlines():
            rows.append(dict(campaign=label,campaign_identity=identity,archive_kind=kind,
                             archive_path=path.as_posix(),**json.loads(line)))
        profile=dict(campaign=label,kind=kind,path=path.as_posix(),manifest_sha256=digest(path/"manifest.json"),
                     files=len(manifest),run_sha256=digest(path/"run.json"),
                     bytes=sum(x["bytes"] for x in manifest.values()))
        if args.backup:
            destination=args.backup/path.relative_to(ROOT)
            if not destination.exists():
                shutil.copytree(path,destination)
            if digest(destination/"manifest.json")!=digest(path/"manifest.json"):
                raise ValueError(f"Backup manifest mismatch: {destination}")
            profile["backup"]=destination.as_posix()
            for name,entry in manifest.items():
                if digest(destination/name)!=entry["sha256"]:
                    raise ValueError(f"Backup mismatch: {destination/name}")
        provenance.append(profile)
    if args.backup:
        sources=args.backup/"application-inputs"
        if not sources.exists():
            shutil.copytree(ROOT/"application-inputs",sources)
        for original in (ROOT/"application-inputs").iterdir():
            if original.is_file() and digest(original)!=digest(sources/original.name):
                raise ValueError(f"Backup input mismatch: {original}")
    with (args.output/"attempts.jsonl").open("w",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    grouped=summary(rows)
    write_json(args.output/"per-seed.json",grouped)
    plot(grouped,args.output)
    counts=Counter((r["campaign"],r["archive_kind"],r["stage"],r["phase"],r["status"]) for r in rows)
    write_json(args.output/"provenance.json",{
        "archives":provenance, "outputs":{p.name:digest(p) for p in args.output.iterdir()},
        "counts":[dict(campaign=k[0],kind=k[1],stage=k[2],phase=k[3],status=k[4],count=v)
                  for k,v in sorted(counts.items())]})
    print(f"Consolidated {len(rows)} attempt rows from {len(provenance)} archives")


if __name__=="__main__":
    main()
