"""Prepare a separate prospective sparse convergence diagnostic on CPU."""
import argparse
from pathlib import Path
from stage_k.common import digest,read,require,save
from stage_k.run import source
from stage_l.design import grid

CASES=(("sparse-dev",(48,64),33101),("sparse-check",(80,96),33201))
METHODS=("M0","F8","F17","F25")

def prepare(out):
    out.mkdir()
    fixtures=out/"fixtures";fixtures.mkdir()
    for name,shape,seed in CASES:
        grid(fixtures/name,shape,seed)
    for gpu in ("3060ti","3090"):
        jobs=[]
        for i,(name,_,_) in enumerate(CASES):
            methods=METHODS[i:]+METHODS[:i]
            if gpu=="3090":methods=methods[::-1]
            f=fixtures/name
            for method in methods:
                mode,code=source(method,read(f/"meta.json"),None)
                require(mode==method and compile(code,"solver.py","exec") is not None,"Payload qualification")
                jobs.append(dict(fixture=f.as_posix(),label=method,method=method,hardware=gpu,
                                 split="development" if name=="sparse-dev" else "diagnostic_check",
                                 probe=False,cost=None,bundle=None,source_pin=None))
        save(out/f"{gpu}.json",jobs)
    save(out/"design.json",dict(calls_per_gpu=32,total_calls=64,warmups_per_batch=1,
         measured_per_batch=3,fixture_pins={n:digest(fixtures/n/"manifest.json") for n,_,_ in CASES},
         plans={g:digest(out/f"{g}.json") for g in ("3060ti","3090")},
         purpose="Forced checkpoint diagnostics; no policy fitting or evaluation fixture reuse"))
    print("8 batches / 32 calls per GPU. Prospective only.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);prepare(p.parse_args().out)
