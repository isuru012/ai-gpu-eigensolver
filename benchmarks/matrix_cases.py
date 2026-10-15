
import numpy as np
from scipy.sparse import diags, issparse

def make_matrix(kind, n=100, seed=42):
    rng = np.random.default_rng(seed)

    if kind == "separated":
        # Easy problem with well-separated eigenvalues
        values = np.arange(1, n + 1, dtype=float)
        return diags(values, format="csr")

    elif kind == "clustered":
        # First five eigenvalues are extremely close
        values = np.arange(1, n + 1, dtype=float)
        values[:5] = 1.0 + np.arange(5) * 1e-5
        return diags(values, format="csr")

    elif kind == "rotated":
        # Non-diagonal symmetric matrix
        M = rng.standard_normal((n, n))
        Q, _ = np.linalg.qr(M)

        values = np.arange(1, n + 1, dtype=float)
        return (Q * values) @ Q.T

    elif kind == "laplacian":
        # Sparse symmetric positive definite matrix
        return diags(
            [
                -np.ones(n - 1),
                2 * np.ones(n),
                -np.ones(n - 1)
            ],
            offsets=[-1, 0, 1],
            format="csr"
        )

    raise ValueError(f"Unknown matrix kind: {kind}")


if __name__ == "__main__":
    cases = [
        "separated",
        "clustered",
        "rotated",
        "laplacian"
    ]

    for case in cases:
        A = make_matrix(case, n=100)

        print(f"\nMatrix: {case}")
        print("Shape:", A.shape)
        print("Sparse:", issparse(A))
        print("Data type:", A.dtype)
        print("Symmetry error:",
              np.linalg.norm(
                  (A - A.T).toarray()
                  if issparse(A)
                  else A - A.T
              ))
