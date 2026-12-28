"""Matched Stage G interventions, using private CPU references."""
from functools import lru_cache

import numpy as np


CASES = ("wide", "local", "effective", "tail", "target", "aligned")


def spectrum(n, case, k=8, width=13):
    if case not in CASES or not 3 <= k <= width - 3 or n <= width + 2:
        raise ValueError("Unsupported spectrum")
    d = np.empty(n)
    d[:k] = np.linspace(.25, .5, k)
    d[k] = .5001 if case == "target" else .6
    d[k+1:width-1] = np.linspace(.63, .74, width-k-2)
    d[width-1] = .8999 if case == "local" else .8
    d[width] = .8001 if case == "effective" else .9
    t = np.linspace(0, 1, n-width-1)
    d[width+1:] = .95 + 1.05 * (t**2 if case == "tail" else t)
    if not np.all(np.diff(d) > 0):
        raise ValueError("Spectrum ordering violation")
    return d


@lru_cache(maxsize=1)
def orientation(n, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    q *= np.sign(np.diag(r))
    return q


def fixture(n, case, seed, rotation):
    d = spectrum(n, case)
    q = orientation(n, rotation)
    a = (q * d) @ q.T
    a = (a + a.T) / 2
    u = q[:, :8]
    x = np.random.default_rng(seed).standard_normal((n, 13))
    if case == "aligned":
        # Same random target coefficients and complement, with 16x stronger target signal.
        x += 15 * u @ (u.T @ x)
    boundary = np.r_[0:14, n-1]
    v = q[:, boundary]
    if (not np.isfinite(a).all() or not np.array_equal(a, a.T)
            or np.linalg.norm(v.T @ v - np.eye(len(boundary)), "fro") > 1e-12
            or np.linalg.norm(a @ v - v * d[boundary], "fro") > 1e-12
            or np.linalg.matrix_rank(x) != 13):
        raise ValueError("Bad fixture")
    return a, x, d, u
