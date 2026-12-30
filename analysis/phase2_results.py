"""Run from repository root with python -B -m analysis.phase2_results."""
import csv
import json
from collections import Counter
from statistics import geometric_mean as gm, median
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2.run import ROOT, MAIN, REPO, PIN, digest, read, identity, sources, schedule, restricted
from ai_lobpcg.broker import verify_manifest
from ai_lobpcg.pilot_adapter.main_registration import verify_round

OUT = Path(__file__).parent/"phase2_results"
OUT.mkdir(exist_ok=True)
reg = read(ROOT/"registration.json")
assert digest(ROOT/"registration.json")=="c49447678e379ae86a5a958c173bbf167fbaf99d4e017cc7355efdd04ab83f0c"
assert identity()==reg["code"] and reg["runtime"]==PIN
assert restricted.validator_fingerprints(REPO)==reg["validators"]
src=sources()
assert reg["sources"]=={n:h for n,(_,h) in src.items()} and reg["schedule"]==schedule(src)
assert len(list(ROOT.glob("batch-*")))==len(reg["schedule"])==130
for name,h in reg["inputs"].items():
    assert digest(ROOT/"inputs"/name)==h
for row in csv.DictReader((OUT.parent/"thresholds/results/sources.csv").open()):
    assert digest(MAIN.parent/row["source"])==row["sha256"]
verify_manifest(MAIN/"reproduction")
for pair in ("pair-01","pair-02","pair-03"):
    for i in range(1,11):
        assert read(MAIN/pair/f"release-{i:03}.json")==verify_round(MAIN,pair,i)
for name in src:
    verify_manifest(MAIN/"final"/name)
    assert read(MAIN/"final"/name/"summary.json")["source_sha256"]==reg["sources"][name]

def save(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

calls=[]
checks=[]
u=np.load(ROOT/"inputs/basis.npy")
for i,b in enumerate(reg["schedule"]):
    folder=ROOT/f"batch-{i:03}"
    assert read(folder/"manifest.json")=={p.name:digest(p) for p in folder.iterdir() if p.name!="manifest.json"}
    receipt=read(folder/"integrity.json")
    assert receipt["runtime_before"]==receipt["runtime_after"]==PIN and receipt["validator_sha256"]==reg["validators"]
    env=read(folder/"environment.json")
    assert env["worker_account"].lower().endswith("\\lobworker") and env["gpu"]=="NVIDIA GeForce RTX 3060 Ti"
    assert env["torch_git"]==read(REPO/"ai_lobpcg/vendor/source.json")["revision"]
    result=read(folder/"result.json")
    raw=list(map(json.loads,(folder/"worker-rows.jsonl").read_text().splitlines()))
    assert result["batch"]==b and result["state"]=="OK" and len(result["rows"])==len(raw)==b["reps"]
    checks.append(dict(batch=i,manifest=digest(folder/"manifest.json"),wall=result["wall_seconds"],worker=result["worker_seconds"]))
    with np.load(ROOT/"inputs"/(b["cell"]+".npz")) as data:
        a,d=data["matrix"],data["values"]
    for j,r in enumerate(result["rows"]):
        assert r["id"]==f"call-{j}" and all(r[k]==v for k,v in raw[j].items())
        assert r["phase"]==("measured" if j else "warmup") and r["status"]=="RETURNED"
        with np.load(folder/f"call-{j}.npz") as data:
            v,x=data["values"],data["vectors"]
        assert v.shape==(8,) and x.shape==(512,8) and v.dtype==x.dtype==np.float64 and np.linalg.matrix_rank(x)==8
        idx=np.argsort(v)
        v,x=v[idx],x[:,idx]
        norms=np.linalg.norm(a@x-x*v,axis=0)
        q=np.linalg.qr(x)[0]
        metrics=dict(residual=max(norms),eigen_error=max(abs(v-d[:8])),orth=np.linalg.norm(x.T@x-np.eye(8)),
            angle=np.linalg.norm(q-u@(u.T@q),2),backward=max(norms/((d[-1]+abs(v))*np.linalg.norm(x,axis=0))),
            relative_eigen_error=max(abs(v-d[:8]))/d[-1],gap=d[8]-d[7],separation=d[8]-max(v))
        for k,val in metrics.items():
            assert np.isclose(val,r[k],rtol=1e-7,atol=1e-15), (i,j,k,val,r[k])
        assert r["native"]==(r["native_count"]>=8) and r["iterations"]<=900
        assert r["absolute_pass"]==(metrics["residual"]<=1e-7 and metrics["orth"]<=1e-8 and metrics["eigen_error"]<=1e-5)
        assert r["scaled_pass"]==(metrics["backward"]<=1e-8 and metrics["angle"]<=1e-4 and metrics["relative_eigen_error"]<=1e-7 and metrics["orth"]<=1e-8)
        assert r["valid"]==(r["native"] and r["scaled_pass"])
        assert np.isclose(r["charged_solution_seconds"],r["total_seconds"]+r["validation_seconds"])
        calls.append(dict(batch=i,**b,**r))
save("verified_calls",calls)
save("batch_checks",checks)
print("verified",len(calls),sum(x["wall"] for x in checks),Counter(r["iterations"] for r in calls[8:]),sum(bool(r["warnings"]) for r in calls))
bench=[r for r in calls[8:] if r["phase"]=="measured"]
assert len(bench)==252 and all(r["valid"] for r in calls)
names=list(src)
labels=["Ref"]+[n[6]+n[-1] for n in names[1:]]
cells=[f"{f}_{e}" for f in ("separated","wide","narrow") for e in (-10,0,10)]
times=["solver_seconds","total_seconds","charged_solution_seconds"]
keys=times+["residual","backward","angle","iterations","orth","relative_eigen_error","eigen_error"]
stats={}
for n in names:
    for c in cells:
        for seed in (103,107):
            g=[r for r in bench if (r["name"],r["cell"],r["seed"])==(n,c,seed)]
            assert len(g)==2
            stats[n,c,seed]={k:median(r[k] for r in g) for k in keys}
rows=[]
for (n,c,s),m in stats.items():
    rows.append(dict(name=n,cell=c,seed=s,**m,**{k+"_speedup":stats["baseline",c,s][k]/m[k] for k in times}))
save("matched",rows)
def hold(n):
    records=list(map(json.loads,(MAIN/"final"/n/"attempts.jsonl").read_text().splitlines()))
    assert all(r["accepted"] for r in records)
    return [median(r["total_seconds"] for r in records if r["case"]==c and r["phase"]=="measurement") for c in sorted({r["case"] for r in records})]
summary=[]
for n in names:
    g=[r for r in rows if r["name"]==n]
    item=dict(name=n,phase1=gm(a/b for a,b in zip(hold("baseline"),hold(n))),
        **{k:median(r[k] for r in g) for k in keys},**{k+"_speedup":gm(r[k+"_speedup"] for r in g) for k in times})
    summary.append(item)
    print(n,*[round(item[k]*1000,2) for k in times],*[round(item[k+"_speedup"],4) for k in times])
save("implementations",summary)
for k in keys[3:]:
    print(k,min(r[k] for r in bench),max(r[k] for r in bench))
print("gate failures",Counter(r["cell"] for r in bench if not r["absolute_pass"]))
print("gap paired",[(k,median(stats[n,f"narrow_{e}",s][k]/stats[n,f"wide_{e}",s][k] for n in names for e in (-10,0,10) for s in (103,107))) for k in ("angle","iterations","backward")])
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
def export(fig,name):
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"{name}.{ext}",dpi=360,bbox_inches="tight")
    plt.close(fig)

for metric,title in [("residual","Maximum absolute residual"),("backward","Maximum backward error"),
                     ("angle","Largest principal-angle sine"),("iterations","Native iteration count")]:
    fig,ax=plt.subplots(figsize=(6.4,3.9))
    if metric in ["angle","iterations"]:
        for s,color in [(103,"#166b88"),(107,"#ba521e")]:
            for i,n in enumerate(names):
                ax.plot([5e-5,.05],[stats[n,f"{f}_0",s][metric] for f in ("narrow","wide")],
                        "o-",color=color,alpha=.65,label=str(s) if not i else None)
        ax.set(xscale="log",xlabel="Boundary gap / operator norm (unit scale)",xticks=[5e-5,.05],xticklabels=["0.00005","0.05"])
        if metric=="iterations":
            ax.set_ylim(19,23)
            ax.text(.5,.64,"All 378 benchmark calls stopped at 21",ha="center",transform=ax.transAxes)
        ax.legend(title="Start seed",frameon=False)
    else:
        for family,style in zip(("separated","wide","narrow"),("o-","s--","^:")):
            series=[[r[metric] for r in rows if r["cell"]==f"{family}_{e}"] for e in (-10,0,10)]
            x=[2**-10,1,1024]
            line,=ax.plot(x,list(map(median,series)),style,label=family.capitalize())
            ax.fill_between(x,list(map(min,series)),list(map(max,series)),color=line.get_color(),alpha=.1)
        ax.set(xscale="log",xlabel="Operator scale s")
        if metric=="residual":
            ax.set_yscale("log")
            ax.axhline(1e-7,color="black",ls=":",label="Absolute gate")
        ax.legend(frameon=False,ncol=2)
    ax.set_ylabel(title)
    ax.grid(alpha=.16)
    export(fig,metric)
matrix=np.array([[gm(r["total_seconds_speedup"] for r in rows if r["name"]==n and r["cell"]==c) for c in cells] for n in names])
save("workload_speedups",[dict(name=n,**dict(zip(cells,v))) for n,v in zip(names,matrix)])
fig,ax=plt.subplots(figsize=(10,4.5))
from matplotlib.colors import CenteredNorm
ax.imshow(matrix,cmap="RdBu",norm=CenteredNorm(vcenter=1,halfrange=max(abs(matrix-1).max()*1.6,.1)),aspect="auto")
ax.set(yticks=range(7),yticklabels=labels,xticks=range(9),xticklabels=[c.replace("_","\n2^") for c in cells],title="Upload through host return • speedup relative to reference")
for (i,j),x in np.ndenumerate(matrix):
    ax.text(j,i,f"{x:.3f}",ha="center",va="center")
export(fig,"heatmap")
fig,ax=plt.subplots(figsize=(7,4))
for i,n in enumerate(names):
    g=[r for r in bench if r["name"]==n]
    ax.scatter([summary[i]["charged_solution_seconds"]*1000]*2,[100,100*sum(r["absolute_pass"] for r in g)/len(g)],label=labels[i],marker="os^DvP*"[i],s=60)
ax.set(xlabel="Median upload through return + validation (ms)",ylabel="Passing measured calls (%)",ylim=(58,109))
ax.text(.02,.86,"Scale-aware",transform=ax.transAxes)
ax.text(.02,.24,"Historical absolute",transform=ax.transAxes)
ax.legend(ncol=4,loc="center",frameon=False)
export(fig,"reliability")
fig,ax=plt.subplots(figsize=(6,3.6))
pairs=[]
for i in range(3):
    a,b=summary[1+i*2:3+i*2]
    ax.plot([0,1],[a["total_seconds_speedup"],b["total_seconds_speedup"]],"o-",label=f"Pair {i+1}")
    pairs.append(dict(pair=i+1,**{k:b[k]/a[k] for k in ["total_seconds_speedup","solver_seconds_speedup","charged_solution_seconds_speedup","angle","backward"]}))
save("paired_ratios_B_over_A",pairs)
ax.set(xticks=[0,1],xticklabels=["Runtime only","Correctness aware"],ylabel="Aggregate speedup (×)",xlim=(-.15,1.4))
ax.legend(frameon=False,loc="center right")
export(fig,"pairs")
fig,ax=plt.subplots(figsize=(7,4))
for i,r in enumerate(summary[1:]):
    ax.plot([i,i],[r["phase1"],r["total_seconds_speedup"]],color=".7")
for k,label in [("phase1","Phase 1 holdout"),("total_seconds_speedup","Phase 2")]:
    ax.scatter(range(6),[r[k] for r in summary[1:]],label=label)
ax.set(xticks=range(6),xticklabels=labels[1:],ylabel="Aggregate upload-through-return speedup (×)")
ax.axhline(1,color="grey",ls=":")
ax.legend(frameon=False,ncol=2,loc="center")
export(fig,"transfer")
sensitivity=[]
for key,t in [("backward",1e-8),("relative_eigen_error",1e-7),("orth",1e-8),("angle",1e-4)]:
    for factor in (.1,1,10):
        sensitivity.append(dict(metric=key,factor=factor,passed=sum(r[key]<=factor*t for r in bench),total=len(bench)))
save("sensitivity",sensitivity)
print(matrix.min(),matrix.max(),pairs)
