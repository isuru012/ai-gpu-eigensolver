"""Appended to an isolated copy of the pinned vendor module by stage()."""
import json
from pathlib import Path
from time import perf_counter
import torch
from torch import _linalg_utils as original


class Products:
    """Local dispatch only. Never patch torch or its global helpers."""
    def __init__(self, a):
        self.a = a
        self.low = a.float()
        self.calls = 0

    def __getattr__(self, name):
        return getattr(original, name)

    def matmul(self, a, x):
        if a is not self.a:
            return original.matmul(a, x)
        if x.dtype != torch.float64:
            raise TypeError("Unexpected block precision")
        self.calls += 1
        return original.matmul(self.low, x.float()).double()

    def qform(self, a, x):
        return x.T @ self.matmul(a, x)


def sync(a):
    if a.is_cuda:
        torch.cuda.synchronize(a.device)


def solve(fn, mode, a, k, X, largest, niter, tol, method, tracker):
    if mode not in ("M0","M1","M2","M3") or a.dtype != torch.float64 or X.dtype != a.dtype:
        raise ValueError("Unsupported mode or input dtype")
    if torch.is_autocast_enabled(a.device.type):
        raise ValueError("Autocast forbidden")
    if a.is_cuda:
        import os
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise RuntimeError("External TF32 override")
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        if torch.backends.cuda.matmul.fp32_precision != "ieee":
            raise RuntimeError("TF32 control failed")
    report = dict(mode=mode, stages=[], history=[], recovery=None,
                  backend="ieee" if a.is_cuda else "cpu")
    offset = 0
    for stage in range(2):
        low = stage == 0 and mode in ("M2","M3")
        single = mode == "M1"
        sync(a)
        start = perf_counter()
        dispatch = Products(a) if low else original
        op, initial = (a.float(), X.float()) if single else (a, X)
        state = {}

        def watch(w):
            step = w.ivars["istep"]
            count = w.ivars["converged_count"]
            state.update(step=step, count=count)
            # Forward cumulative iteration numbers without changing native stopping.
            w.ivars["istep"] = step + offset
            try:
                tracker(w)
            finally:
                w.ivars["istep"] = step
            if mode == "M3" and low:
                x = w.X[:, :k]
                r = a @ x - x * w.E[:k]
                nr = torch.linalg.vector_norm(r, dim=0)
                gap = torch.linalg.vector_norm(r - w.R[:, :k], dim=0)
                # Avoid unstable ratios when both quantities vanish.
                signal = bool((gap.max() >= nr.max()).item())
                report["history"].append([step, nr.max().item(), gap.max().item()])
                if signal or count >= k or step >= niter // 2:
                    state["reason"] = ("residual_gap" if signal else
                                       "native_stop" if count >= k else "reserve_half")
                    state["restart"] = w.X.clone()
                    w.bvars["force_stop"] = True

        try:
            fn.__globals__["_utils"] = dispatch
            e, v = fn(op, k=k, X=initial, largest=largest, niter=niter-offset,
                      tol=tol, method=method, tracker=watch)
        finally:
            fn.__globals__["_utils"] = original
        sync(a)
        if e.dtype != op.dtype or v.dtype != op.dtype or (low and not dispatch.calls):
            raise TypeError("Unexpected solver precision or missing products")
        offset += state["step"]
        report["stages"].append(dict(seconds=perf_counter()-start, steps=state["step"],
            native=state["count"], products32=dispatch.calls if low else 0,
            arithmetic="mixed" if low else str(op.dtype)))
        if "restart" not in state:
            return e, v, report
        report["recovery"] = state["reason"]
        if offset >= niter:
            raise RuntimeError("No recovery budget")
        X = state.pop("restart")
        if not torch.isfinite(X).all():
            raise ValueError("Unusable restart")
        sync(a)
        then = perf_counter()
        X, triangular = torch.linalg.qr(X, mode="reduced")
        if torch.linalg.matrix_rank(triangular) != X.shape[1]:
            raise ValueError("Deficient restart block")
        sync(a)
        report["restart_seconds"] = perf_counter()-then
        del dispatch
    raise RuntimeError("Recovery exhausted")


def bind(fn, mode, folder=None):
    receipts = []

    def run(a, **kwargs):
        e, v, info = solve(fn, mode, a, **kwargs)
        receipts.append(info)
        if folder:
            with (Path(folder)/"precision.jsonl").open("a") as out:
                out.write(json.dumps(info, allow_nan=False)+"\n")
        return e, v
    run.receipts = receipts
    return run
