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


def test_dense_tolerance_and_paired_confirmation():
    from gpu_application.run import CONFIG, native_tolerance, paired_trials
    from gpu_baseline.common import read_json

    cfg = read_json(CONFIG.with_name("dense.json"))
    candidates = cfg["candidates"][:2]
    limits = {"maximum_absolute_residual":1e-7,"orthogonality_error_frobenius":1e-8}
    norm = 174.0511563649604
    assert native_tolerance(candidates[0],norm,limits)==native_tolerance(candidates[1],norm,limits)
    np.testing.assert_allclose(native_tolerance(candidates[0],norm,limits),1.436359309361816e-10,rtol=1e-12,atol=0)
    assert native_tolerance(candidates[0],2*norm,limits)==native_tolerance(candidates[0],norm,limits)/2
    assert native_tolerance({"tol":5e-9},norm,limits)==5e-9
    rows = list(paired_trials(cfg,"confirm",candidates))
    assert len(rows)==14
    assert [row[0] for row in rows[2:6]]==[candidates[0],candidates[1],candidates[1],candidates[0]]
    for candidate in candidates:
        for seed in (54,55):
            assert [r[2] for r in rows if r[0]==candidate and r[1]==seed and r[3]=="measurement"]==[1,2,3]


def test_fashion_image_archive_md5s_and_corruption(tmp_path):
    import pytest
    from gpu_application.fixtures import FASHION

    assert FASHION["train"][1] == "8d4fb7e6c68d591d4c3dfef9ec88bf0d"
    assert FASHION["test"][1] == "bef4ecab320f06d8554ea6380940ec79"
    (tmp_path/FASHION["test"][0]).write_bytes(b"corrupted archive")
    with pytest.raises(ValueError, match="Fashion-MNIST archive digest mismatch"):
        build({"family":"kernel","split":"test","n":32,"k":8},tmp_path)


def test_continuation_checks_frozen_selection_and_historical_identity(tmp_path):
    import json
    import pytest
    from gpu_application.continuation import continuation
    from gpu_application.fixtures import digest

    spec = {"id":"fashion8192"}
    cfg, limits = {"design":1}, {"gate":1}
    heldout, training = tmp_path/"fashion8192", tmp_path/"fashion4096"
    heldout.mkdir()
    training.mkdir()

    def write(root, name, record, encoding="utf-8"):
        (root/name).write_text(json.dumps(record), encoding=encoding)

    def manifest(root, *names):
        write(root,"manifest.json",{name:{"sha256":digest(root/name)} for name in names})

    write(heldout,"run.json",{"config":cfg,"limits":limits,"spec":spec,"source":{"fixture":"old"}})
    write(heldout,"attempts.jsonl",{"reason":"Fashion-MNIST archive digest mismatch"})
    manifest(heldout,"run.json","attempts.jsonl")
    write(training,"selection.json",{"winner":"dense-width125"})
    manifest(training,"selection.json")
    write(tmp_path,"frozen-fashion.json",{"candidate":"dense-width125",
          "development":"fashion4096/selection.json",
          "selection_sha256":digest(training/"selection.json").upper()},encoding="utf-8-sig")
    assert continuation(tmp_path,cfg,spec,limits)["frozen_candidate"]=="dense-width125"
    with pytest.raises(ValueError,match="historical design"):
        continuation(tmp_path,cfg,spec,{"gate":2})
    write(training,"selection.json",{"winner":"another"})
    with pytest.raises(ValueError,match="Historical checksum mismatch"):
        continuation(tmp_path,cfg,spec,limits)
