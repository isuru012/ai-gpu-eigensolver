"""Offline read-only validation of Stage S. No campaign lock or solver invocation."""
import csv
from scipy.linalg import subspace_angles
from phase3_screen.broker import *

OUT=Path(__file__).parent
SHA="4c97a2ac0830b5625f6ea4ecda86e1feef3645f82d092c445c4b22fbdb062460"


def export(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    reg=registration()
    require(digest(ROOT/"registration.json")==SHA and read(ROOT/"registration.json")==reg==read(HERE/"registration.json"),"Identity")
    require(len(list(ROOT.glob("batch-*")))==156,"count")
    records=[]; calls=[]; curves=[]
    for i,b in enumerate(reg["jobs"]):
        folder=ROOT/f"batch-{i:03}"
        require(not reserve(folder),"missing")
        if i%13==0:
            print(i,b,flush=True)
            data=fixture(b["n"],b["gaps"],b["seed"],b["orientation"])
            a,x,d,u=data
        require(read(folder/"reservation.json")==dict(batch=b,inputs=hashes(data),registration=SHA),"reservation")
        saved=read(folder/"result.json")
        compare(saved,check(folder,b,data,reg))
        records.append(saved)
        m=b["mode"]
        for j,(r,t) in enumerate(zip(saved["rows"],lines(folder/"screen.jsonl"))):
            file=folder/(r["id"]+".npz")
            with np.load(file,allow_pickle=False) as z:
                v,e=z["vectors"],z["values"]
            rho=np.linalg.norm(a@v-v*e,axis=0)
            numbers=dict(residual=max(rho),backward=max(rho/((2+abs(e))*np.linalg.norm(v,axis=0))),
                    orthogonality=np.linalg.norm(v.T@v-np.eye(8)),eigenvalue=max(abs(np.sort(e)-d[:8])),
                    subspace=max(np.sin(subspace_angles(u,v))))
            for k,num in numbers.items():
                require(np.isclose(r[k],num,atol=5e-15,rtol=1e-7),k)
            require(r["valid"] and r["native_count"]>=8 and numbers["residual"]<=1e-7 and
                    numbers["orthogonality"]<=1e-8 and numbers["eigenvalue"]<=1e-5,"gate")
            require(r["total_seconds"]>=r["solver_seconds"]>0 and r["warmup"]==(j==0),"time")
            sw=r["steps_mixed"]
            norms=np.max(t["working_norms"],axis=1)
            hist=t["history"]
            require(np.all(norms>=0) and all(0<step<=sw and np.shape([h,g])==(2,8)
                and np.isfinite([h,g]).all() for step,h,g in hist),"history")
            if m.startswith("F") or m=="Cold17":
                require(sw==int(m[1:] if m.startswith("F") else 17) and r["trigger"]=="fixed","fixed")
            elif m!="M0":
                require(r["trigger"] in ("gap","native","reserve"),"switch")
                if r["trigger"]=="gap":
                    require(hist[-1][0]==sw,"gap")
                    if m not in ("Pair2","M3f"):
                        require([step for step,h,g in hist if max(g)>=max(h)]==[sw],"crossing")
                if m=="M3e":
                    require([z[0] for z in hist]==[j+1 for j in range(2,sw) if norms[j]>=norms[j-2]],"stagnation")
            row=dict(batch=i,position=i%13+1,n=b["n"],g8=b["gaps"][0],g13=b["gaps"][1],seed=b["seed"],
                     orientation=b["orientation"],mode=m,**r,mixed_s=t.get("mixed_s",0),
                     repair_s=t.get("repair_s",0),high_s=t.get("high_s",t.get("stages",[{}])[0].get("seconds")),
                     last_low=norms[sw-1] if sw else 0,early_factor=(norms[16]/norms[7])**(1/9),
                     manifest=digest(folder/"manifest.json"),export=digest(file))
            calls.append(row)
            for step,value in enumerate(norms,1):
                curves.append(dict(batch=i,call=j,step=step,stage="mixed" if step<=sw else "fp64",max_norm=value))
    require(nominate(records)==read(ROOT/"selection.json"),"nomination")
    export("calls.csv",calls);export("history.csv",curves)
    print(len(calls),sum(not r["warmup"] for r in calls),digest(ROOT/"selection.json"))

if __name__=="__main__":
    main()
