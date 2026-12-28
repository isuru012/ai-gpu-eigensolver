"""Diagnostic payload for separate future protected runs on resident tensors."""
from time import perf_counter
import torch


@torch.no_grad()
def measure(a, block, repeats=20):
    if not a.is_cuda or a.dtype != torch.float64 or block.dtype != a.dtype:
        raise ValueError("Resident FP64 inputs required")
    if torch.is_autocast_enabled("cuda"):
        raise ValueError("Autocast forbidden")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    low = a.float()
    small = block.float()
    reference = a @ block
    gram = block.T @ block
    tasks = {"fp64":lambda:a@block,"fp32":lambda:low@small,
             "mixed":lambda:(low@block.float()).double(),
             "cast_A":lambda:a.float(),"cast_X":lambda:block.float(),
             "gram":lambda:block.T@block,"eigh":lambda:torch.linalg.eigh(gram)}
    rows=[]
    for name, task in tasks.items():
        for i in range(repeats+3):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t=perf_counter()
            start.record()
            result=task()
            end.record()
            torch.cuda.synchronize()
            wall=perf_counter()-t
            rel=None
            if name in ("fp64","fp32","mixed"):
                rel=float(torch.linalg.norm(result.double()-reference)/torch.linalg.norm(reference))
            rows.append(dict(name=name,warmup=i<3,wall=wall,device_ms=start.elapsed_time(end),
                             relative=rel,shape=list(block.shape),layout=str(a.layout)))
            del result
    return rows
