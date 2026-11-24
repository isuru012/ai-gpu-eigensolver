"""CPU application fixtures and independent extremal references."""
import gzip
import hashlib
from pathlib import Path
import struct

import numpy as np
from scipy import sparse
from scipy.io import mmread
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

# Archive MD5s from https://github.com/zalandoresearch/fashion-mnist#get-the-data
FASHION = {
    "train": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d", 60000),
    "test": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79", 10000),
}


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def centered_kernel(images):
    matrix = cdist(images, images, "sqeuclidean")
    sample = matrix[:512, :512]
    distances = sample[np.triu_indices(len(sample), 1)]
    scale = float(np.median(distances[distances > 0]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid bandwidth sample")
    matrix *= -0.5 / scale
    np.exp(matrix, out=matrix)
    means = matrix.mean(axis=0)
    matrix -= means
    matrix -= means[:, None]
    matrix += means.mean()
    # Copy one triangle in row segments to remove rounding asymmetry.
    for i in range(1, len(matrix)):
        matrix[i, :i] = matrix[:i, i]
    return matrix, scale


def build(spec, data):
    n, k = spec["n"], spec["k"]
    meta = {}
    family = spec["family"]
    if family == "sparse":
        path = data / (spec["id"]+".mtx")
        a = sparse.csr_matrix(mmread(path), dtype=np.float64)
        a.sum_duplicates()
        a.eliminate_zeros()
        if a.shape != (n,n) or a.nnz != spec["nnz"] or (a-a.T).nnz:
            raise ValueError("Sparse input differs from catalog dimensions or symmetry")
        meta.update(source_sha256=digest(path), source=path.name)
        start = np.random.default_rng(42).standard_normal(n)
        # Shift-invert locates modes near zero. SA separately checks the low end.
        values, vectors = eigsh(a, k=k+1, sigma=0, which="LM", v0=start, maxiter=10000)
        smallest = float(eigsh(a, k=1, which="SA", v0=start, maxiter=10000)[0][0])
        largest = float(eigsh(a, k=1, which="LA", v0=start, maxiter=10000)[0][0])
        if smallest <= 0 or abs(smallest-values.min()) > 1e-6*abs(smallest):
            raise ValueError("Sparse low-end cross-check could not establish SPD/reference")
        norm = largest
        meta.update(minimum_ritz=smallest, maximum_ritz=largest,
                    min_diagonal=float(a.diagonal().min()), max_diagonal=float(a.diagonal().max()),
                    max_abs_entry=float(abs(a.data).max()))
    elif family == "rotated":
        q, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((n,n)))
        spectrum = np.r_[np.linspace(1, 2, k), np.linspace(4, 8, n-k)]
        a = (q*spectrum) @ q.T
        values, vectors, norm = spectrum[:k+1], q[:,:k+1], 8.0
        meta["matrix_seed"] = 42
    else:
        name, md5, count = FASHION[spec["split"]]
        path = data/name
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise ValueError("Fashion-MNIST archive digest mismatch")
        with gzip.open(path, "rb") as stream:
            if struct.unpack(">IIII", stream.read(16)) != (2051,count,28,28):
                raise ValueError("Unexpected Fashion-MNIST IDX header")
            pixels = np.frombuffer(stream.read(), dtype=np.uint8).reshape(count,784)
        # Optional stress workload uses a separate sample stream.
        seed = 43 if spec.get("optional") else 42
        indices = np.random.default_rng(seed).permutation(count)[:n]
        a, scale = centered_kernel(pixels[indices].astype(np.float64)/255)
        values, vectors = eigh(a, subset_by_index=(n-k-1,n-1), driver="evr")
        norm = float(values[-1])
        meta.update(source_sha256=digest(path), source=name, matrix_seed=seed,
                    sample_indices=indices.tolist(), bandwidth_squared=scale)
    finite = a.data if sparse.issparse(a) else a
    if not np.isfinite(finite).all():
        raise ValueError("Nonfinite operator")
    order = np.argsort(values)[::-1] if family=="kernel" else np.argsort(values)
    values, vectors = values[order], vectors[:,order]
    residual = np.linalg.norm(a@vectors-vectors*values,axis=0)
    gap = float(abs(values[k]-values[k-1]))
    meta.update(norm=norm, gap=gap, reference_residuals=residual.tolist())
    if gap <= 100*max(float(residual.max()), np.finfo(float).eps*norm):
        raise ValueError("Reference cutoff unresolved; request full cluster or improve reference")
    return a, values[:k], vectors[:,:k], meta


def validate(a, values, vectors, ref, basis, norm, limits, largest):
    if (values.shape != ref.shape or vectors.shape != basis.shape or
            any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (values,vectors))):
        raise ValueError("Malformed eigenpairs")
    order = np.argsort(values)[::-1] if largest else np.argsort(values)
    values, vectors = values[order], vectors[:,order]
    residuals = np.linalg.norm(a@vectors-vectors*values,axis=0)
    errors = abs(values-ref)
    orth = float(np.linalg.norm(vectors.T@vectors-np.eye(len(ref))))
    backward = residuals / ((norm+abs(values))*np.linalg.norm(vectors,axis=0))
    q, _ = np.linalg.qr(vectors)
    metrics = {"maximum_absolute_residual":float(residuals.max()),
               "maximum_absolute_eigenvalue_error":float(errors.max()),
               "orthogonality_error_frobenius":orth}
    failures = [name for name,value in metrics.items() if not np.isfinite(value) or value>limits[name]]
    return dict(metrics, failures=failures, validation_status="FAIL" if failures else "PASS",
                residuals=residuals.tolist(), backward_errors=[float(x) if np.isfinite(x) else None for x in backward],
                eigenvalue_errors=errors.tolist(),
                subspace_sine=float(np.linalg.norm(q-basis@(basis.T@q),2)) if np.linalg.matrix_rank(vectors)==len(ref) else None)
