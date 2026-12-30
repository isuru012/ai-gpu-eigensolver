"""Regenerate summaries from private evidence without running any solver."""
import csv
from collections import defaultdict
from statistics import median
from scipy.linalg import subspace_angles
from phase3_profile.broker import *
from phase3_profile.cost import match

OUT=Path(__file__).parent
SHA="5033ed1212027e4a08a87ca6fa73c2893fcd3c980e8c18214567fd24265b935a"


def export(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)


def union(intervals):
    end=total=0
    for a,b in sorted(intervals):
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total


def timeline(folder,f):
    events=[x for x in read(folder/"operations.json")["traceEvents"] if x.get("ph")=="X"]
    s=next(x for x in events if x["name"]=="P.solve" and x.get("cat")=="user_annotation")
    a,b=s["ts"],s["ts"]+s["dur"]
    gpu=[]; waits=[]
    for x in events:
        lo=max(x["ts"],a); hi=min(x["ts"]+x["dur"],b)
        if lo>=hi: continue
        if x.get("cat") in ("kernel","gpu_memcpy","gpu_memset"): gpu.append((lo,hi))
        if x.get("cat") in ("cuda_driver","cuda_runtime") and "synchronize" in x["name"].lower():
            waits.append((lo,hi))
    require(abs(union(gpu)+f["device_exclusive_us"]["uncovered"]-s["dur"])<.01,"union")
    return dict(active=union(gpu)/1000,wait=union(waits)/1000,
                idle_wait=(union(gpu+waits)-union(gpu))/1000,
                span=s["dur"]/1000,kernels=f["kernel_count"],
                **{k:v/1000 for k,v in f["device_exclusive_us"].items()})


def main():
    reg=registration()
    require(read(ROOT/"registration.json")==reg==read(HERE/"registration.json") and
            digest(ROOT/"registration.json")==SHA,"registration")
    require(len(list(ROOT.glob("batch-*")))==12,"batches")
    calls=[]; summary=[]; ops=[]; group={}
    for i,b in enumerate(reg["jobs"]):
        n,m=b["n"],b["mode"]
        path=ROOT/f"batch-{i:03}"
        require(not reserve(path),"missing")
        if m=="M0":
            data=fixture(n,[.1,.1],171,317)
            a,x,d,u=data
            pool=defaultdict(list)
        require(read(path/"reservation.json")==dict(batch=b,inputs=hashes(data),registration=SHA),"reservation")
        result=check(path,b,data,reg)
        require(result==read(path/"result.json"),"reconstruction")
        group[m]=result
        f=result["profile"]
        for j,(r,t) in enumerate(zip(result["rows"],lines(path/"development.jsonl"))):
            with np.load(path/(r["id"]+".npz"),allow_pickle=False) as z:
                v,e=z["vectors"],z["values"]
            res=np.array([np.linalg.norm(a@y-l*y) for y,l in zip(v.T,e)])
            metrics=dict(residual=max(res),eigenvalue=max(abs(np.sort(e)-d[:8])),
                backward=max(res/((2+abs(e))*np.linalg.norm(v,axis=0))),
                orthogonality=np.linalg.norm(v.T@v-np.eye(8)),subspace=max(np.sin(subspace_angles(u,v))))
            for key,value in metrics.items():
                require(np.isclose(value,r[key],atol=5e-15,rtol=1e-7),key)
            require(r["valid"] and r["native_count"]>=8 and max(res)<=1e-7 and
                    metrics["eigenvalue"]<=1e-5 and metrics["orthogonality"]<=1e-8,"independent gate")
            sw=t.get("switch",0)
            if m.startswith("M3"):
                period=1 if m=="M3a" else 2
                require([p[0] for p in t["history"]]==list(range(period,sw+1,period)) and
                        [i for i,h,g in t["history"] if max(g)>=max(h)]==[sw],"trigger")
            if m=="F17": require(sw==17,"fixed")
            calls.append(dict(**b,**r,switch=sw,reason_switch=t.get("reason"),manifest=digest(path/"manifest.json")))
        matched=0; lowtime=0; ref=0
        for p in f["operator_rows"]:
            key=str((p["shapes"],p["strides"]))
            if m=="M0": pool[key].append(p["us"])
            low=p["output"]=="torch.float32"
            baseline=median(pool[key]) if low and key in pool else None
            if baseline:
                matched+=1; lowtime+=p["us"]; ref+=baseline
            ops.append(dict(**b,**p,matched64_us=baseline))
        stats=timeline(path,f)
        row=dict(**b,**stats,checks=r["checks"],switch=sw,finish_steps=r["iterations"]-sw,
            allocated=r["peak_allocated_bytes"]/2**20,reserved=r["peak_reserved_bytes"]/2**20,
            matched=matched,low=r["products32"],weighted=ref/lowtime if matched else None,
            saved_ms=(ref-lowtime)/1000,wrapper_excess_ms=r["solver_seconds"]*1000-stats["span"])
        if m!="M0": row["ratio"]=next(v for v in match(group) if v["mode"]==m)["matched_median_ratio"]
        print(n,m,*[round(row.get(k) or 0,3) for k in ("active","wait","idle_wait","matched","low","ratio","weighted","saved_ms","wrapper_excess_ms")],flush=True)
        summary.append(row)
    export("calls.csv",calls); export("summary.csv",summary); export("products.csv",ops)


if __name__=="__main__":
    main()
