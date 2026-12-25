"""Development payload, appended after the frozen module and engine, before binding."""
import torch
from time import perf_counter

PERIODS={"M3a":1,"M3b":2,"M3c":5,"M3d":10}
FIXED={"F8":8,"F17":17,"F25":25}
POLICIES=set(PERIODS)|set(FIXED)|{"M3e","M3f","Pair2","Cold17","Cold2"}


def pair_signal(high, gap, scale, n, target=1e-7):
    # Guard ratios at a conservative FP64 dot-product noise estimate.
    u=2.0**-53
    floor=(n*u/(1-n*u))*scale
    denominator=torch.maximum(high,floor)
    ratio=gap/denominator.clamp_min(torch.finfo(high.dtype).tiny)
    return ratio, ((ratio>=1) & (gap>=target)).any()


def prototype(fn, policy, a, k, X, largest, niter, tol, method, tracker):
    if policy not in POLICIES or not 2<=niter<=900 or k!=8 or X.shape!=(len(a),13):
        raise ValueError("Unregistered policy or shape")
    if a.dtype!=torch.float64 or X.dtype!=a.dtype or torch.is_autocast_enabled(a.device.type):
        raise TypeError("FP64 inputs without autocast required")
    if a.is_cuda:
        import os
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")=="1":
            raise RuntimeError("Forced TF32")
        torch.backends.cuda.matmul.fp32_precision="ieee"
        if torch.backends.cuda.matmul.fp32_precision!="ieee":
            raise RuntimeError("FP32 backend")
    sync(a)
    start=perf_counter()
    op=Products(a)
    events=[]
    state={}
    estimates=[]
    history=[]
    period=PERIODS.get(policy,2)
    fixed=FIXED.get(policy,17 if policy=="Cold17" else None)
    cold=policy in ("Cold17","Cold2")

    def monitor(w):
        tracker(w)
        step=w.ivars["istep"]
        x=w.X[:,:k]
        reason=None
        due=fixed is None and step%period==0
        if policy in ("M3e","M3f"):
            cheap=torch.linalg.vector_norm(w.R[:,:k],dim=0).max().item()
            estimates.append(cheap)
            due=step>=3 and cheap>=estimates[-3]
            if policy=="M3f":
                # Compare the working residual to a one-unit roundoff scale.
                due=due or cheap<=torch.finfo(torch.float32).eps*w.fvars["A_norm"]
        if fixed and step>=fixed:
            reason="fixed"
        if due:
            fresh=a@x-x*w.E[:k]
            high=torch.linalg.vector_norm(fresh,dim=0)
            gap=torch.linalg.vector_norm(fresh-w.R[:,:k],dim=0)
            if policy in ("Pair2","M3f"):
                scale=(w.fvars["A_norm"]+w.E[:k].abs())*torch.linalg.vector_norm(x,dim=0)
                ratios,signal=pair_signal(high,gap,scale,len(a))
            else:
                signal=gap.max()>=high.max()
            if signal.item():
                reason="gap"
            history.append((step,high,gap))
        if reason or w.ivars["converged_count"]>=k or step>=niter//2:
            state.update(reason=reason or ("native" if w.ivars["converged_count"]>=k else "reserve"),
                         switch=step, block=X.clone() if cold else w.X.clone())
            w.bvars["force_stop"]=True

    prior=fn.__globals__["_utils"]
    try:
        fn.__globals__["_utils"]=op
        fn(a,k=k,X=X.clone(),largest=largest,niter=niter,tol=tol,method=method,tracker=monitor)
    finally:
        fn.__globals__["_utils"]=prior
    sync(a)
    mixed_end=perf_counter()
    if history:
        checks=torch.stack([torch.stack((h,g)) for _,h,g in history])
        if not torch.isfinite(checks).all():
            raise ValueError("Nonfinite monitor")
    block=state.pop("block")
    if not torch.isfinite(block).all():
        raise ValueError("Nonfinite restart")
    if not cold:
        block,r=torch.linalg.qr(block,mode="reduced")
        if torch.linalg.matrix_rank(r)!=block.shape[1]:
            raise ValueError("Deficient restart")
    sync(a)
    restart_end=perf_counter()

    def track64(w):
        j=w.ivars["istep"]
        events.append(j)
        w.ivars["istep"]=state["switch"]+j
        try:
            tracker(w)
        finally:
            w.ivars["istep"]=j

    e,v=fn(a,k=k,X=block,largest=largest,niter=niter-state["switch"],tol=tol,
           method=method,tracker=track64)
    sync(a)
    state.update(policy=policy,cold=cold,products32=op.calls,steps64=events[-1],
                 mixed_s=mixed_end-start,repair_s=restart_end-mixed_end,
                 high_s=perf_counter()-restart_end,
                 history=[(i,h.tolist(),g.tolist()) for i,h,g in history])
    return e,v,state
