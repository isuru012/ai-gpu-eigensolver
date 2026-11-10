import numpy as np


def absolute_residuals(A, eigenvalues, eigenvectors):
    return np.linalg.norm(A @ eigenvectors - eigenvectors * eigenvalues, axis=0)


def normalized_residuals(A, eigenvalues, eigenvectors):
    A_norm = np.linalg.norm(A.toarray() if hasattr(A, "toarray") else A, ord=2)
    residuals = []
    for i in range(len(eigenvalues)):
        v = eigenvectors[:, i]
        lam = eigenvalues[i]
        r = A @ v - lam * v
        denom = (A_norm + abs(lam)) * np.linalg.norm(v)
        residuals.append(np.linalg.norm(r) / denom)
    return np.array(residuals)


def orthogonality_error(eigenvectors):
    k = eigenvectors.shape[1]
    return np.linalg.norm(eigenvectors.T @ eigenvectors - np.eye(k), ord="fro")


def max_eigenvalue_error(computed, reference):
    return float(np.max(np.abs(np.asarray(computed) - np.asarray(reference))))


def validation_summary(
    A,
    eigenvalues,
    eigenvectors,
    reference_eigenvalues=None,
    residual_threshold=None,
    orthogonality_threshold=None,
    eigenvalue_threshold=None,
):
    eigenvalues = np.asarray(eigenvalues)
    eigenvectors = np.asarray(eigenvectors)


    # Validate input dimensions before numerical calculations.
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")

    if eigenvalues.ndim != 1:
        raise ValueError("Eigenvalues must be a 1D array")

    if eigenvectors.ndim != 2:
        raise ValueError("Eigenvectors must be a 2D array")

    n = A.shape[0]
    k = len(eigenvalues)

    if eigenvectors.shape != (n, k):
        raise ValueError(
            f"Expected eigenvectors of shape {(n, k)}, "
            f"got {eigenvectors.shape}"
        )

    if k == 0 or k > n:
        raise ValueError("Invalid number of eigenpairs")

    if reference_eigenvalues is not None:
        reference = np.asarray(reference_eigenvalues)

        if reference.shape != (k,):
            raise ValueError(
                "Reference eigenvalue dimensions do not match"
            )


    # Reject nonfinite eigenvalues and eigenvectors immediately.
    if not np.all(np.isfinite(eigenvalues)):
        return {
            "maximum_absolute_residual": float("nan"),
            "maximum_normalized_residual": float("nan"),
            "orthogonality_error": float("nan"),
            "maximum_eigenvalue_error": None,
            "passed": False,
        }

    if not np.all(np.isfinite(eigenvectors)):
        return {
            "maximum_absolute_residual": float("nan"),
            "maximum_normalized_residual": float("nan"),
            "orthogonality_error": float("nan"),
            "maximum_eigenvalue_error": None,
            "passed": False,
        }

    abs_res = absolute_residuals(A, eigenvalues, eigenvectors)
    norm_res = normalized_residuals(A, eigenvalues, eigenvectors)
    orth_err = orthogonality_error(eigenvectors)

    eig_err = None

    if reference_eigenvalues is not None:
        reference_eigenvalues = np.asarray(reference_eigenvalues)
        eig_err = max_eigenvalue_error(
            eigenvalues, reference_eigenvalues
        )

    # All calculated metrics must be finite.
    metrics = [
        np.max(abs_res),
        np.max(norm_res),
        orth_err,
    ]

    if eig_err is not None:
        metrics.append(eig_err)

    passed = bool(np.all(np.isfinite(metrics)))

    # Apply the existing provisional validation criteria.
    if residual_threshold is not None:
        passed = passed and bool(
            np.max(abs_res) <= residual_threshold
        )

    if orthogonality_threshold is not None:
        passed = passed and bool(
            orth_err <= orthogonality_threshold
        )

    if eigenvalue_threshold is not None:
        passed = passed and (
            eig_err is not None
            and bool(eig_err <= eigenvalue_threshold)
        )

    return {
        "maximum_absolute_residual": float(np.max(abs_res)),
        "maximum_normalized_residual": float(np.max(norm_res)),
        "orthogonality_error": float(orth_err),
        "maximum_eigenvalue_error": eig_err,
        "passed": bool(passed),
    }
