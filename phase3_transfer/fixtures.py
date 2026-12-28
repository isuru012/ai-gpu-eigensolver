"""CPU references for the proposed workload-transfer qualification."""
from pathlib import Path
import gzip
import hashlib
import struct

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.io import mmread
from scipy.sparse.linalg import eigsh

from gpu_application.fixtures import FASHION, centered_kernel, digest
from gpu_convergence.analysis import grid_reference
from gpu_performance.cases import make_problem
from phase3_gap.fixtures import fixture as controlled

INPUTS = Path("artifacts/application-inputs")
THERMAL_SHA256 = "260f4a65c7dd22ce6e87b1035169c14d53fbe44639f0005e46207e057fce70ee"
CASES = {
    "fashion2048": (2048, True, False),
    "fashion8192": (8192, True, False),
    "grid48x60": (2880, False, True),
    "thermal1": (82654, True, True),
    "controlled512": (512, False, False),
}
LIMITS = dict(maximum_absolute_residual=1e-7, maximum_absolute_eigenvalue_error=1e-5,
              orthogonality_error_frobenius=1e-8)


def fashion(n):
    name, md5, count = FASHION["train"]
    source = INPUTS / name
    if hashlib.md5(source.read_bytes()).hexdigest() != md5:
        raise ValueError("Official Fashion-MNIST digest mismatch")
    with gzip.open(source, "rb") as stream:
        if struct.unpack(">IIII", stream.read(16)) != (2051, count, 28, 28):
            raise ValueError("Unexpected IDX header")
        images = np.frombuffer(stream.read(), np.uint8).reshape(count, 784)
    occupied = np.r_[np.random.default_rng(42).permutation(count)[:4096],
                     np.random.default_rng(43).permutation(count)[:16384]]
    pool = np.setdiff1d(np.arange(count), occupied)
    selected = np.random.default_rng(8101 if n == 2048 else 8102).permutation(pool)
    # Distinct, preregistered samples without overlap.
    if n == 8192:
        small = np.random.default_rng(8101).permutation(pool)[:2048]
        selected = selected[~np.isin(selected, small)]
    indices = selected[:n]
    a, scale = centered_kernel(images[indices].astype(np.float64)/255)
    values, basis = eigh(a, subset_by_index=(n-9,n-1), driver="evr")
    return a, values[::-1], basis[:, ::-1], float(values[-1]), dict(
        source=source.name, sha256=digest(source), indices=indices.tolist(), scale=scale)


def thermal():
    source = INPUTS / "thermal1.mtx"
    if digest(source) != THERMAL_SHA256:
        raise ValueError("thermal1 source identity mismatch")
    a = sparse.csr_matrix(mmread(source), dtype=np.float64)
    a.sum_duplicates()
    a.eliminate_zeros()
    if a.shape != (82654,82654) or a.nnz != 574458 or (a-a.T).nnz:
        raise ValueError("thermal1 differs from catalog dimensions or symmetry")
    x = np.random.default_rng(8103).standard_normal(a.shape[0])
    values, basis = eigsh(a, k=9, which="LA", v0=x, tol=1e-12, maxiter=10000)
    cross = eigsh(a, k=10, which="LM", v0=x[::-1].copy(), tol=1e-12, maxiter=10000,
                  return_eigenvectors=False)
    if not np.allclose(np.sort(cross)[-9:], values, rtol=1e-10, atol=1e-10):
        raise ValueError("Independent ARPACK magnitude/search comparison differs")
    return a, values[::-1], basis[:, ::-1], float(values[-1]), dict(
        source=source.name, sha256=digest(source), catalog_spd=True, numerical_spd_certificate=False)


def build(case):
    n, largest, is_sparse = CASES[case]
    if case.startswith("fashion"):
        a, values, u, norm, meta = fashion(n)
    elif case == "thermal1":
        a, values, u, norm, meta = thermal()
    elif case == "grid48x60":
        grid = (48,60)
        a, _, _ = make_problem(dict(family="grid", grid=grid, k=8, block=13), 0, 0)
        d, _, _, _, u = grid_reference(grid, 9)
        values, norm, meta = d[:9], float(d[-1]), dict(grid=list(grid))
    else:
        a, _, d, u = controlled(n, "target", 8201, 8104)
        values, norm, meta = d[:9], 2., dict(orientation=8104, gap=.0001)
    x = np.random.default_rng(8201).standard_normal((n,13))
    # Constructed control has an analytic ninth value and a checked target basis.
    size = min(u.shape[1], 9)
    if a.shape != (n,n) or u.shape[0] != n or size < 8 or len(values) != 9:
        raise ValueError("Reference dimensions")
    residual = float(np.max(np.linalg.norm(a@u[:,:size]-u[:,:size]*values[:size], axis=0)))
    orth = float(np.linalg.norm(u[:,:size].T@u[:,:size]-np.eye(size),"fro"))
    gap = float(abs(values[8]-values[7]))
    if (not np.isfinite([norm, residual, gap, orth]).all() or norm <= 0 or
            residual > 1e-9 or orth > 1e-10 or gap <= 100*max(residual,np.finfo(float).eps*norm)):
        raise ValueError(f"Reference budget or resolution failed in {case}: {norm, residual, gap, orth}")
    tol = min(5e-9, 1e-7/(2*norm*np.sqrt(1+1e-8)))
    return a, x, values[:8], u[:,:8], dict(meta, norm=norm, gap=gap, tol=float(tol),
                                           reference_residual=residual, reference_orth=orth)
