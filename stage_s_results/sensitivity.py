"""Leave each 4096 spectrum out while preserving equal size weights."""
from .analyze import tables,gm,modes,sizes,export
from statistics import median

cells=tables()
out=[]
for g,h in sorted({k[1:3] for k in cells if k[0]==4096}):
    for m in modes:
        v=[gm(c[m]["speed_valid_seconds"] for k,c in cells.items()
              if k[0]==n and not (n==4096 and k[1:3]==(g,h))) for n in sizes]
        out.append(dict(drop_g8=g,drop_g13=h,mode=m,speedup=gm(v)))
export("sensitivity.csv",out)
for m in modes:
    v=[r["speedup"] for r in out if r["mode"]==m]
    rows=[c[m] for k,c in cells.items() if k[0]==4096]
    print(m,round(min(v),4),round(max(v),4),*[round(median(r[k] for r in rows),5)
          for k in ("solver_seconds","total_seconds","valid_seconds","steps_mixed","steps64","checks","peak_allocated_bytes")])
