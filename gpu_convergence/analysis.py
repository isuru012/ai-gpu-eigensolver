"""Analytic grid eigenspaces and a fixed polynomial grid preconditioner."""

import numpy as np
from scipy import sparse


def grid_reference(grid, k):
    nx, ny = grid
    ix, iy = np.arange(1, nx + 1), np.arange(1, ny + 1)
    sx = 4 * np.sin(np.pi * ix / (2 * (nx + 1))) ** 2
    sy = 4 * np.sin(np.pi * iy / (2 * (ny + 1))) ** 2
    values = (sy[:, None] + sx).ravel()
    order = np.argsort(values, kind="stable")
    spectrum = values[order]
    cutoff = spectrum[k - 1]
    # Roundoff allowance for grouping analytic modes, independent of acceptance.
    rounding = 64 * np.finfo(float).eps * spectrum[-1]
    first = int(np.searchsorted(spectrum, cutoff - rounding, side="left"))
    end = int(np.searchsorted(spectrum, cutoff + rounding, side="right"))
    modes = []
    vectors = []
    for index in order[:end]:
        y, x = divmod(index, nx)
        modes.append([int(x + 1), int(y + 1)])
        vx = np.sqrt(2 / (nx + 1)) * np.sin(np.pi * (x + 1) * ix / (nx + 1))
        vy = np.sqrt(2 / (ny + 1)) * np.sin(np.pi * (y + 1) * iy / (ny + 1))
        vectors.append(np.kron(vy, vx))
    return spectrum, first, end, modes, np.column_stack(vectors)


def grid_subspace_metrics(grid, vectors):
    k = vectors.shape[1]
    spectrum, first, end, modes, reference = grid_reference(grid, k)
    result = {
        "boundary_value": float(spectrum[k - 1]),
        "boundary_cluster_ranks": [first + 1, end],
        "boundary_cluster_modes_xy": modes[first:end],
        "gap_after_boundary_cluster": float(spectrum[end] - spectrum[end - 1])
        if end < spectrum.size else None,
        "cut_splits_cluster": k < end,
        "sin_largest_principal_angle": None,
        "returned_outside_enclosing_reference_norm": None,
        "strictly_lower_reference_outside_returned_norm": None,
    }
    if np.linalg.matrix_rank(vectors) < k:
        return result
    basis, _ = np.linalg.qr(vectors, mode="reduced")
    outside = float(np.linalg.norm(basis - reference @ (reference.T @ basis), ord=2))
    result["returned_outside_enclosing_reference_norm"] = outside
    if first:
        lower = reference[:, :first]
        result["strictly_lower_reference_outside_returned_norm"] = float(
            np.linalg.norm(lower - basis @ (basis.T @ lower), ord=2)
        )
    if k == end:
        result["sin_largest_principal_angle"] = outside
    return result


def neumann3(matrix):
    """Four-term SPD approximate inverse of the unscaled Dirichlet grid."""
    identity = sparse.eye(matrix.shape[0], format="csr")
    q = identity - matrix / 8.0
    q2 = q @ q
    result = (identity + q + q2 + q2 @ q) / 8.0
    result.eliminate_zeros()
    return result.tocsr()
