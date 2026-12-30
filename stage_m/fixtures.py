"""Fresh, deterministic holdout and development fixtures for Stage M."""
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy import sparse

from stage_k.common import digest, inventory, read, require, save
from stage_k.fixtures import prepare
from stage_l.run import fixtures, operator, validate_export

# Matrix and initial-block seeds are distinct and used exactly once.
RECIPES = {
    "development": (
        ("m-dev-dense-a", "dense", (2048,), 51001, 51101),
        ("m-dev-dense-b", "dense", (4096,), 51002, 51102),
        ("m-dev-aniso", "anisotropic", (41, 57), 51003, 51103),
        ("m-dev-thermal", "layered", (59, 67), 51004, 51104),
    ),
    "holdout": (
        ("m-test-dense-a", "dense", (2048,), 52001, 52101),
        ("m-test-dense-b", "dense", (8192,), 52002, 52102),
        ("m-test-aniso", "anisotropic", (53, 73), 52003, 52103),
        ("m-test-thermal", "layered", (71, 83), 52004, 52104),
    ),
}


def axis(size, conductance):
    diagonal = conductance[:-1] + conductance[1:]
    off = -conductance[1:-1]
    return sparse.diags((off, diagonal, off), (-1, 0, 1), shape=(size, size)), eigh_tridiagonal(diagonal, off)


def generate(folder, family, shape, matrix_seed, start_seed):
    rng = np.random.default_rng(matrix_seed)
    if family == "dense":
        prepare(folder, "dense", shape[0], 8, 13, matrix_seed)
        meta = read(folder / "meta.json")
        # Change the full spectrum as well as the basis/ordering through an
        # independently seeded positive affine transformation.
        gain, shift = rng.uniform(.8, 1.2), rng.uniform(.02, .08)
        matrix = np.load(folder / "matrix.npy", mmap_mode="r+")
        matrix *= gain
        matrix.flat[::shape[0]+1] += shift
        matrix.flush()
        del matrix
        with np.load(folder / "reference.npz") as ref:
            values, vectors = gain * ref["values"] + shift, ref["vectors"]
        meta.update(norm=gain * meta["norm"] + shift, gap=gain * meta["gap"],
                    gain=gain, shift=shift)
    else:
        m, n = shape
        if family == "anisotropic":
            wx = np.full(m + 1, rng.uniform(.12, .28))
            wy = np.full(n + 1, rng.uniform(.75, 1.))
        else:
            # Separable unit-temperature boundary diffusion with conductivity
            # jumps along both axes. This is a synthetic thermal analogue.
            wx = np.repeat(rng.uniform(.12, 1., 4), (m + 4)//4)[:m+1]
            wy = np.repeat(rng.uniform(.12, 1., 4), (n + 4)//4)[:n+1]
        x, (ex, vx) = axis(m, wx)
        y, (ey, vy) = axis(n, wy)
        matrix = sparse.kronsum(y, x, format="coo")
        sums = ex[:, None] + ey
        indices = np.argsort(sums, axis=None)[:9]
        ix, iy = np.unravel_index(indices, sums.shape)
        values = sums[ix, iy][:8]
        vectors = np.column_stack([np.kron(vx[:, i], vy[:, j]) for i, j in zip(ix[:8], iy[:8])])
        folder.mkdir()
        np.savez(folder / "a.npz", indices=np.vstack((matrix.row, matrix.col)).astype("int64"), data=matrix.data)
        meta = dict(n=m*n, k=8, block=13, sparse=True, largest=False, nnz=matrix.nnz,
                    norm=float(sums[-1, -1]), gap=float(sums[ix[8], iy[8]] - values[-1]),
                    conductance_x=wx.tolist(), conductance_y=wy.tolist())
    require(meta["gap"] > 1e-10, "Unresolved target gap")
    meta.update(family=family, shape=shape, seed=matrix_seed, start_seed=start_seed, tol=5e-9)
    np.save(folder / "x.npy", np.random.default_rng(start_seed).standard_normal((meta["n"], 13)))
    np.savez(folder / "reference.npz", values=values, vectors=vectors)
    for name in ("meta.json", "manifest.json"):
        (folder / name).unlink(missing_ok=True)
    save(folder / "meta.json", meta)
    check = validate_export(folder, meta, folder / "reference.npz")
    require(not check["failures"] and check["maximum_absolute_residual"] <= 1e-9
            and check["orthogonality_error_frobenius"] <= 1e-10, "Fresh reference qualification")
    raw = operator(folder, meta)
    a = sparse.coo_matrix((raw[1], raw[0]), shape=(meta["n"], meta["n"])).tocsr() if meta["sparse"] else raw
    require(np.linalg.norm(a @ vectors - vectors * values, axis=0).max() < meta["gap"]/100,
            "Reference residual too large for boundary gap")
    save(folder / "manifest.json", inventory(folder))
    fixtures(folder)
    return digest(folder / "manifest.json")


def prepare_split(root, split):
    root.mkdir()
    return {name: generate(root / name, family, shape, seed, start)
            for name, family, shape, seed, start in RECIPES[split]}
