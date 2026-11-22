"""Backward errors for the standard eigenproblem, used for diagnostics."""

import numpy as np

from validation.eigenpair_checks import absolute_residuals


def standard_backward_errors(matrix, eigenvalues, eigenvectors, matrix_2_norm):
    """Evaluate Duersch et al. (2018), Eq. (9), with B = I.

    Supply the spectral norm of the matrix. Each eigenvector is a column.
    The quotient is undefined for a zero eigenvector or a zero denominator.
    """
    eigenvalues = np.asarray(eigenvalues)
    eigenvectors = np.asarray(eigenvectors)
    if (eigenvalues.ndim != 1
            or eigenvectors.shape != (matrix.shape[0], eigenvalues.size)):
        raise ValueError("Incompatible eigenpair dimensions")
    if not np.isfinite(matrix_2_norm) or matrix_2_norm < 0:
        raise ValueError("Expected a finite, nonnegative matrix spectral norm")
    denominator = (matrix_2_norm + np.abs(eigenvalues)) * np.linalg.norm(
        eigenvectors, axis=0
    )
    if np.any(~np.isfinite(denominator) | (denominator <= 0)):
        raise ValueError("Backward error requires a finite, positive denominator")
    return absolute_residuals(matrix, eigenvalues, eigenvectors) / denominator
