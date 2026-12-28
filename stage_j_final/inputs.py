"""Private Stage J staging. The sealed archive uses basis, the validator uses vectors."""
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import sparse

from stage_j_execution.live import e, h

FILES = {"a.npz", "x.npy", "reference.npz", "meta.json"}
METRICS = ("norm", "tol")


def fixture_data(data, case):
    label = f"Holdout fixture {case['id']}"
    n = case["n"]
    keys = ("indices", "data") if case["sparse"] else ("matrix",)
    h.require(set(data.files) == {*keys, "initial", "values", "basis"},
              f"{label}: sealed archive has unexpected fields")
    operator = {key: data[key] for key in keys}
    initial, values, basis = (data[key] for key in ("initial", "values", "basis"))
    arrays = [initial, values, basis, operator[keys[-1]]]
    h.require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays),
              f"{label}: nonfinite or non-FP64 arrays")
    h.require(initial.shape == (n,13) and values.shape == (8,) and basis.shape == (n,8),
              f"{label}: sealed reference dimensions")
    if case["sparse"]:
        idx, val = operator["indices"], operator["data"]
        h.require(idx.dtype == np.int64 and idx.shape == (2,val.size) and val.ndim == 1
                  and val.size > 0 and idx.min() >= 0 and idx.max() < n,
                  f"{label}: invalid sparse COO arrays")
        a = sparse.coo_matrix((val,idx),shape=(n,n)).tocsr()
        h.require((a-a.T).nnz == 0, f"{label}: nonsymmetric sparse matrix")
    else:
        a = operator["matrix"]
        h.require(a.shape == (n,n) and np.array_equal(a,a.T), f"{label}: nonsymmetric dense matrix")
    residual = np.linalg.norm(a@basis-basis*values,axis=0).max()
    orth = np.linalg.norm(basis.T@basis-np.eye(8),"fro")
    h.require(case["k"]==8 and case["block"]==13 and case["gap"]>0
              and np.isfinite([case["norm"],case["tol"],case["gap"]]).all()
              and case["norm"]>0 and case["tol"]>0
              and residual<=1e-9 and orth<=1e-10
              and np.all(np.diff(values)<=0 if case["largest"] else np.diff(values)>=0),
              f"{label}: CPU reference or metadata failed")
    return operator, initial, dict(values=values, vectors=basis)


def compare(out, operator, initial, reference, meta):
    h.require(out.is_dir() and set(h.seal(out))==FILES and
              h.read(out/"manifest.json")==h.seal(out) and h.read(out/"meta.json")==meta,
              f"{out.name}: staged manifest or metadata mismatch")
    for name, arrays in (("a.npz",operator), ("reference.npz",reference)):
        with np.load(out/name,allow_pickle=False) as copy:
            h.require(set(copy.files)==set(arrays),f"{out.name}/{name}: staged schema mismatch")
            for key, value in arrays.items():
                h.require(copy[key].dtype==value.dtype and np.array_equal(copy[key],value),
                          f"{out.name}/{name}: archived array differs at {key}")
    block = np.load(out/"x.npy",allow_pickle=False)
    h.require(block.dtype==initial.dtype and np.array_equal(block,initial),f"{out.name}: initial block changed")


def read_and_stage(root, sealed, reg, nominations, closed, *, stage=False):
    e.released_holdout(sealed,reg["holdout"],nominations,closed)
    seal = h.read(sealed/"seal.json")
    cases = seal["cases"]
    h.require(seal["design"]==reg["design"] and len(cases)==3 and
              [c["id"] for c in cases]==[1,2,3] and {c["file"] for c in cases}==set(seal["files"]),
              "Sealed fixture inventory")
    h.require(not root.exists() or root.is_dir(), "Invalid final staging root")
    for path in root.iterdir() if root.exists() else ():
        h.require(path.is_dir() and not path.is_symlink() and
                  re.fullmatch(r"(?:fixture-[123]|pending-fixture-[123]-[a-z0-9_]+)",path.name),
                  "Unknown final staging entry; preserve and reconcile")
        if path.name.startswith("pending-"):
            print(f"Preserving interrupted staging directory {path.name}. No GPU calls allocated.",flush=True)
    output = []
    for case in cases:
        name = f"fixture-{case['id']}"
        out = root/name
        with np.load(sealed/case["file"],allow_pickle=False) as data:
            operator, initial, reference = fixture_data(data,case)
        meta = {k:case[k] for k in METRICS}
        if out.exists():
            compare(out,operator,initial,reference,meta)
        elif stage:
            # Retain an interrupted pending staging directory. Publish only complete stages.
            pending = Path(tempfile.mkdtemp(prefix=f"pending-{name}-",dir=root))
            np.savez(pending/"a.npz",**operator)
            np.save(pending/"x.npy",initial)
            np.savez(pending/"reference.npz",**reference)
            h.save(pending/"meta.json",meta)
            h.save(pending/"manifest.json",h.seal(pending))
            compare(pending,operator,initial,reference,meta)
            pending.rename(out)
        output.append((dict(case=name,n=case["n"],largest=case["largest"],sparse=case["sparse"]),out))
    return output
