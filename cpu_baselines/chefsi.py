
import numpy as np

# Reproducible experiment
rng = np.random.default_rng(42)

n = 100
k = 3
subspace_size = 8
filter_degree = 20
max_iterations = 60
tolerance = 1e-7

# Symmetric positive definite test matrix
A = np.diag(np.arange(1, n + 1, dtype=float))

# Known bounds for this controlled synthetic example
cutoff = 10.5
upper_bound = 100.0

center = (upper_bound + cutoff) / 2
radius = (upper_bound - cutoff) / 2


def chebyshev_filter(A, Q, degree):
    """Apply a Chebyshev polynomial filter."""

    def scaled_operator(X):
        return (A @ X - center * X) / radius

    T0 = Q
    T1 = scaled_operator(Q)

    for _ in range(2, degree + 1):
        T0, T1 = T1, 2 * scaled_operator(T1) - T0

    return T1


# Random orthonormal starting subspace
Q, _ = np.linalg.qr(
    rng.standard_normal((n, subspace_size))
)

# CheFSI iterations
for iteration in range(1, max_iterations + 1):

    # Apply polynomial filtering
    Y = chebyshev_filter(A, Q, filter_degree)

    # Orthogonalize the filtered subspace
    Q, _ = np.linalg.qr(Y)

    # Rayleigh-Ritz projection
    projected_A = Q.T @ A @ Q
    eigenvalues, rotations = np.linalg.eigh(projected_A)

    # Update approximate eigenvectors
    Q = Q @ rotations

    selected_values = eigenvalues[:k]
    selected_vectors = Q[:, :k]

    residuals = np.linalg.norm(
        A @ selected_vectors
        - selected_vectors * selected_values,
        axis=0
    )

    if np.max(residuals) < tolerance:
        break

# Validate results
expected = np.arange(1, k + 1)

orthogonality_error = np.linalg.norm(
    selected_vectors.T @ selected_vectors - np.eye(k)
)

print("Iterations:", iteration)
print("Computed eigenvalues:", selected_values)
print("Expected eigenvalues:", expected)
print("Residuals:", residuals)
print("Orthogonality error:", orthogonality_error)

assert np.allclose(selected_values, expected, atol=1e-6)
assert np.max(residuals) < 1e-6
assert orthogonality_error < 1e-8

print("SUCCESS: CPU CheFSI passed validation.")
