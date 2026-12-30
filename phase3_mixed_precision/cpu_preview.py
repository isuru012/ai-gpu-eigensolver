"""Print evidence to stdout, never create a GPU registration."""
import json
import tempfile
from pathlib import Path
import torch
from .study import fixture, validate, stage, CONFIG


@torch.no_grad()
def preview():
    torch.set_num_threads(1)
    for n in CONFIG["qualification"]["sizes"]:
        a,x,d,u=fixture(n,[.1,.1],171)
        for mode in CONFIG["modes"]:
            with tempfile.TemporaryDirectory() as tmp:
                scope=dict(__file__=str(Path(tmp)/"solver.py"),__name__="candidate")
                exec(compile(stage(mode),"solver.py","exec"),scope)
                fn=scope["lobpcg"]
                e,v=fn(torch.from_numpy(a),k=8,X=torch.from_numpy(x.copy()),largest=False,
                       niter=CONFIG["cap"],tol=CONFIG["tol"],method="ortho",tracker=lambda w:None)
                info=fn.receipts[0]
                metrics=validate(a,d,u,e.numpy(),v.numpy(),info["stages"][-1]["native"])
                print(json.dumps(dict(n=n,seed=171,trace=info,metrics=metrics),allow_nan=False))


if __name__=="__main__":
    preview()
