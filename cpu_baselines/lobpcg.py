
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import lobpcg

# Reproducible experiment
rng = np.random.default_rng(42)

# Matrix size and number of required eigenpairs
n = 100
k = 3

# A symmetric positive definite diagonal matrix
A = diags(
    np.arange(1, n + 1, dtype=float),
    format="csr"
)

# Random initial eigenvector estimates
X = rng.standard_normal((n, k))

# Solve for the three smallest eigenpairs
eigenvalues, eigenvectors = lobpcg(
    A,
    X,
    largest=False,
    tol=1e-6,
    maxiter=250
)

# Known exact eigenvalues
expected = np.arange(1, k + 1)

# Numerical correctness checks
residuals = np.linalg.norm(
    A @ eigenvectors - eigenvectors * eigenvalues,
    axis=0
)

orthogonality_error = np.linalg.norm(
    eigenvectors.T @ eigenvectors - np.eye(k)
)

print("Computed eigenvalues:", eigenvalues)
print("Expected eigenvalues:", expected)
print("Residuals:", residuals)
print("Orthogonality error:", orthogonality_error)

assert np.allclose(eigenvalues, expected, atol=1e-5)
assert np.max(residuals) < 1e-5
assert orthogonality_error < 1e-6

print("SUCCESS: CPU LOBPCG passed validation.")
