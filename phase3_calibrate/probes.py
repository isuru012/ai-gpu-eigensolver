"""Appended to the pinned solver for Stage I. Probes run on call-0 only."""
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import _linalg_utils as torch_linalg


def timed(op, device, repeats, sync_each=False):
    cuda = device.type == "cuda"
    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    for _ in range(3):
        op()
    samples = []
    for _ in range(3):
        sync()
        if cuda:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = perf_counter()
        if cuda:
            begin.record()
        for _ in range(repeats):
            op()
            if sync_each:
                sync()
        if cuda:
            end.record()
        sync()
        samples.append(dict(wall_seconds=(perf_counter()-start)/repeats,
                            stream_seconds=begin.elapsed_time(end)/1000/repeats if cuda else None))
    return samples


def probes(a, x):
    device = a.device
    rows = []
    cuda = device.type == "cuda"
    def record(name, operation, width=0, repeats=8, sync_each=False):
        rows.append(dict(operation=name,width=width,
                         samples=timed(operation,device,repeats,sync_each)))
    allocated = torch.cuda.memory_allocated(device) if cuda else None
    record("matrix_cast", a.float, repeats=3)
    low = a.float()
    with_low = torch.cuda.memory_allocated(device) if cuda else None
    for width in (8,13,39):
        # Synthetic blocks with real workload row count and representative widths.
        block = x[:, torch.arange(width, device=device) % x.shape[1]].contiguous()
        single = block.float()
        record("product64",lambda: torch_linalg.matmul(a,block),width)
        record("product32",lambda: torch_linalg.matmul(low,single),width)
        record("product32_with_casts",lambda: torch_linalg.matmul(low,block.float()).double(),width)
    block = x[:,:8].contiguous()
    eig = torch.zeros(8,device=device,dtype=a.dtype)
    work = torch.zeros_like(block)
    def discrepancy():
        accurate = a@block-block*eig
        high = torch.linalg.vector_norm(accurate,dim=0)
        gap = torch.linalg.vector_norm(accurate-work,dim=0)
        return gap.max() >= high.max()
    record("norms",lambda: torch.linalg.vector_norm(work,dim=0),8)
    record("monitor_device",discrepancy,8)
    record("monitor_host",lambda: discrepancy().item(),8)
    record("idle_sync",lambda: None,repeats=16,sync_each=True)
    def repair():
        _,r = torch.linalg.qr(x,mode="reduced")
        return torch.linalg.matrix_rank(r).item()
    record("qr_rank",repair,x.shape[1],repeats=3)
    return dict(rows=rows, allocated_before=allocated,allocated_with_low=with_low,
                peak_allocated=torch.cuda.max_memory_allocated(device) if cuda else None,
                peak_reserved=torch.cuda.max_memory_reserved(device) if cuda else None)


def instrument(solve, mode):
    index = 0
    def run(a, **kwargs):
        nonlocal index
        index += 1
        if index != 1:
            return solve(a, **kwargs)
        trace = []
        tracker = kwargs["tracker"]
        def track(w):
            tracker(w)
            step = w.ivars["istep"]
            if step in (5,10,17,25):
                block = w.X[:,:kwargs["k"]]
                theta = w.E[:kwargs["k"]]
                r64 = a@block-block*theta
                trace.append(dict(step=step,native=w.ivars["converged_count"],
                                  ritz=theta.tolist(),working=torch.linalg.vector_norm(w.R[:,:len(theta)],dim=0).tolist(),
                                  accurate=torch.linalg.vector_norm(r64,dim=0).tolist()))
        kwargs["tracker"] = track
        answer = solve(a, **kwargs)
        report = dict(mode=mode, n=a.shape[0], layout=str(a.layout), trace=trace,
                      microbench=probes(a,kwargs["X"]) if mode=="F25" else None)
        with (Path(__file__).parent/"calibration.json").open("x",encoding="utf-8") as stream:
            json.dump(report,stream,allow_nan=False)
        return answer
    return run
