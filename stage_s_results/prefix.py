"""Additional saved-state checks. No reconstruction of missing iterates."""
from .audit import *
from collections import Counter


def main():
    counts=Counter()
    for i,b in enumerate(registration()["jobs"]):
        if i%13==0:
            cache={}
            n=b["n"]
            d=np.r_[np.linspace(.25,.5,8),np.linspace(.5+b["gaps"][0],.8,5),np.linspace(.8+b["gaps"][1],2,n-13)]
            # Broad bounds suffice for an inexpensive diagnostic of ambiguous cadence.
        t=lines(ROOT/f"batch-{i:03}"/"screen.jsonl")
        cache[b["mode"]]=t
        for r in t:
            if b["mode"] in ("M3f","Pair2"):
                triggers=[j for j,h,g in r["history"] if any(y>=x and y>=1e-7 for x,y in zip(h,g))]
                require(triggers==[r["switch"]],"pair discrepancy")
                counts["pair"]+=1
                if b["mode"]=="M3f":
                    a,x,*_=fixture(n,b["gaps"],b["seed"],b["orientation"]) if r is t[0] else (a,x)
                    estimate=np.linalg.norm(a@x)/np.linalg.norm(x)
                    w=np.max(r["working_norms"][:r["switch"]],axis=1)
                    require([j+1 for j,z in enumerate(w) if (j>=2 and z>=w[j-2]) or z<=estimate*2**-23]
                            ==[j for j,h,g in r["history"]],"M3f cadence")
                    counts["cadence"]+=1
        if i%13==12:
            for m,k in [("F17","F25"),("F17","Cold17"),("M3b","Cold2")]:
                for p,q in zip(cache[m],cache[k]):
                    j=p["switch"]
                    counts[m+k+" equal"]+=int(p["working_norms"][:j]==q["working_norms"][:j])
    print(counts)

if __name__=="__main__":
    main()
