from pathlib import Path
import tempfile

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

from gpu_application.fixtures import build, centered_kernel, validate
from gpu_application.run import estimate, load_fixture, prepare, trials


def test_centered_kernel_and_largest_validation():
    x = np.random.default_rng(42).normal(size=(30, 8))
    a, bandwidth = centered_kernel(x)
    eigenvalues, vectors = np.linalg.eigh(a)
    assert bandwidth > 0
    assert eigenvalues[0] > -1e-12
    np.testing.assert_allclose(a.sum(axis=1), 0, atol=1e-12)
    limits = {"maximum_absolute_residual":1e-7,"maximum_absolute_eigenvalue_error":1e-5,
              "orthogonality_error_frobenius":1e-8}
    result = validate(a,eigenvalues[-2:],vectors[:,-2:],eigenvalues[-2:][::-1],
                      vectors[:,-2:],eigenvalues[-1],limits,True)
    assert result["validation_status"] == "PASS"
    assert result["subspace_sine"] < 1e-12
    assert validate(a,eigenvalues[:2],vectors[:,:2],eigenvalues[-2:][::-1],
                    vectors[:,-2:],eigenvalues[-1],limits,True)["validation_status"] == "FAIL"


def test_sparse_fixture_stays_sparse():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        spec = {"id":"fixture","family":"sparse","n":20,"nnz":20,"k":2}
        mmwrite(root/"fixture.mtx",sparse.diags(np.arange(1.,21.)))
        meta = prepare(root,spec,root)
        a,values,_ = load_fixture(root,spec)
        assert sparse.issparse(a)
        assert meta["gap"] > 0
        np.testing.assert_allclose(values,[1,2])
        assert estimate(spec)["gpu_bytes"] > 0


def test_rotated_reference_and_schedule():
    spec = {"id":"rotated","family":"rotated","n":32,"k":8}
    matrix,values,vectors,meta=build(spec,Path("."))
    np.testing.assert_allclose(matrix@vectors,vectors*values,atol=1e-13)
    assert abs(meta["gap"]-2)<1e-13
    assert len(list(trials({"seeds":{"confirm":[54,55]}},"confirm",[{"id":"control"}])))==7
