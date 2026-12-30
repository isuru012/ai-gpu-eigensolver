import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent/"ai_lobpcg/vendor"
CONFIG = json.loads((HERE/"config.json").read_text())
PIN = "a26a20a42eab31cf2fedbbe70a94bb90249941d50965c24348775df0a754bff2"


def stage(mode):
    import hashlib
    if mode not in ("M0","M1","M2","M3"):
        raise ValueError("AI policies disabled")
    source = (VENDOR/"solver.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("Vendor mismatch")
    return source + b"\n" + (HERE/"engine.py").read_bytes() + (
        f"\nlobpcg = bind(lobpcg, '{mode}', Path(__file__).parent)\n").encode()


def fixture(n, gaps, seed, orientation=317, scale=1.):
    d = np.r_[np.linspace(.25,.5,8), np.linspace(.5+gaps[0],.8,5),
              np.linspace(.8+gaps[1],2,n-13)] * scale
    q, r = np.linalg.qr(np.random.default_rng(orientation).normal(size=(n,n)))
    q *= np.sign(r.diagonal())
    a = (q*d) @ q.T
    a = (a+a.T)*.5
    x = np.random.default_rng(seed).normal(size=(n,13))
    if np.linalg.norm(a@q[:,:14]-q[:,:14]*d[:14]) > 1e-12*scale:
        raise ValueError("Fixture accuracy")
    return a, x, d, q[:,:8]


def validate(a, d, u, e, v, count):
    if (e.shape != (8,) or v.shape != u.shape or e.dtype != v.dtype
            or e.dtype not in (np.float32,np.float64)
            or not np.isfinite(e).all() or not np.isfinite(v).all()):
        return dict(valid=False, reason="malformed")
    e, v = e.astype(float), v.astype(float)
    if np.linalg.matrix_rank(v) != 8:
        return dict(valid=False, reason="rank")
    residuals = np.linalg.norm(a@v-v*e,axis=0)
    eta = residuals / ((d[-1]+abs(e))*np.linalg.norm(v,axis=0))
    r = float(max(residuals))
    err = float(max(abs(np.sort(e)-d[:8])))
    orth = float(np.linalg.norm(v.T@v-np.eye(8)))
    z = np.linalg.qr(v)[0]
    angle = float(np.linalg.norm(z-u@(u.T@z),2))
    gates = dict(native=count>=8,residual=r<=1e-7,eigenvalue=err<=1e-5,orthogonality=orth<=1e-8)
    return dict(valid=all(gates.values()),reason=",".join(k for k,b in gates.items() if not b),
                residual=r, backward=float(max(eta)), eigenvalue=err, orthogonality=orth,
                subspace=angle, gates=gates)


def schedule(name):
    spec = CONFIG[name]
    modes = CONFIG["modes"]
    output = []
    for n in spec["sizes"]:
        for gaps in spec["gaps"]:
            for seed in spec["seeds"]:
                i = len(output)//4 % 4
                for mode in modes[i:]+modes[:i]:
                    output.append(dict(n=n,gaps=gaps,seed=seed,mode=mode,reps=spec["reps"]))
    return output


def policy(data):
    # Schema only. Never evaluate model-generated expressions.
    if (type(data) is not dict or set(data) != {"products","trigger","fallback"}
            or data["products"] not in ("fp32","fp64")
            or data["trigger"] not in ("gap","half_budget","residual_floor")
            or data["fallback"] != "fp64_once"):
        raise ValueError("Policy rejected")
    return data
