"""Scaling fixtures and independent, nondensifying eigenpair checks."""

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.spatial.distance import cdist

from validation.backward_error import standard_backward_errors
from validation.eigenpair_checks import absolute_residuals, orthogonality_error


def dimensions(spec):
    if spec["family"] == "grid":
        nx, ny = spec["grid"]
        n = nx * ny
        nnz = 5 * n - 2 * (nx + ny)
    elif spec["family"] in ("rotated", "gaussian"):
        n = spec["dimension"]
        nnz = n * n
    else:
        raise ValueError(f"Unknown matrix family {spec['family']}")
    return n, nnz


def estimate_bytes(n, nnz, block, layout):
    matrix = 24 * nnz if layout == "coo" else 8 * n * n
    workspace = 20 * 8 * n * block + 12 * 8 * (3 * block) ** 2
    return {"matrix_bytes": matrix, "modeled_workspace_bytes": workspace,
            "modeled_total_bytes": matrix + workspace}


def make_problem(spec, matrix_seed, initial_seed):
    n, _ = dimensions(spec)
    block = spec.get("block", spec["k"])
    if spec["family"] == "grid":
        nx, ny = spec["grid"]
        tx = sparse.diags((-1.0, 2.0, -1.0), (-1, 0, 1), shape=(nx, nx), format="csr")
        ty = sparse.diags((-1.0, 2.0, -1.0), (-1, 0, 1), shape=(ny, ny), format="csr")
        matrix = sparse.kronsum(tx, ty, format="csr")
        sx = 4 * np.sin(np.pi * np.arange(1, nx + 1) / (2 * (nx + 1))) ** 2
        sy = 4 * np.sin(np.pi * np.arange(1, ny + 1) / (2 * (ny + 1))) ** 2
        spectrum = np.sort((sy[:, None] + sx).ravel())
    elif spec["family"] == "gaussian":
        rng = np.random.default_rng(matrix_seed)
        features = rng.random((n, spec["features"]))
        matrix = cdist(features, features, metric="sqeuclidean")
        matrix *= -0.5
        np.exp(matrix, out=matrix)
        spectrum = eigvalsh(matrix, driver="evr")
    else:
        rng = np.random.default_rng(matrix_seed)
        basis, _ = np.linalg.qr(rng.standard_normal((n, n)))
        spectrum = np.concatenate((np.linspace(1.0, 2.0, 8), np.linspace(4.0, 8.0, n - 8)))
        matrix = (basis * spectrum) @ basis.T
    initial = np.random.default_rng(initial_seed).standard_normal((n, block))
    return matrix, initial, spectrum


def validate(matrix, values, vectors, spectrum, k, limits):
    if values.shape != (k,) or vectors.shape != (matrix.shape[0], k):
        raise ValueError("Unexpected eigenpair dimensions")
    if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (values, vectors)):
        raise ValueError("Expected finite float64 eigenpairs")
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    norm = float(max(abs(spectrum[0]), abs(spectrum[-1])))
    residuals = absolute_residuals(matrix, values, vectors)
    backward = standard_backward_errors(matrix, values, vectors, norm)
    value_errors = np.abs(values - spectrum[:k])
    orth_error = float(orthogonality_error(vectors))
    metrics = {
        "maximum_absolute_residual": float(residuals.max()),
        "maximum_absolute_eigenvalue_error": float(value_errors.max()),
        "orthogonality_error_frobenius": orth_error,
    }
    passed = all(np.isfinite(value) and value <= limits[key] for key, value in metrics.items())
    return {
        **metrics,
        "validation_status": "PASS" if passed else "FAIL",
        "matrix_2_norm": norm,
        "maximum_backward_error": float(backward.max()),
        "reference_gap_at_k": float(spectrum[k] - spectrum[k - 1]),
        "absolute_residuals": residuals.tolist(),
        "backward_errors": backward.tolist(),
        "absolute_eigenvalue_errors": value_errors.tolist(),
    }
