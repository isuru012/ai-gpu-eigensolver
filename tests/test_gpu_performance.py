from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import issparse

from gpu_baseline.common import read_json
from gpu_performance.cases import dimensions, make_problem, validate
from gpu_performance.run import BASELINE_CONFIG, attempt, load_profile, main, summarize


class PerformanceFixtureTests(unittest.TestCase):
    def test_reference_spectra_and_fixture_layouts(self):
        for spec in ({"family": "grid", "grid": [5, 7], "k": 4},
                     {"family": "rotated", "dimension": 32, "k": 4}):
            with self.subTest(family=spec["family"]):
                matrix, x, spectrum = make_problem(spec, 42, 43)
                n, nnz = dimensions(spec)
                dense = matrix.toarray() if issparse(matrix) else matrix
                self.assertEqual(dense.shape, (n, n))
                self.assertEqual(np.count_nonzero(dense), nnz)
                np.testing.assert_array_equal(x, np.random.default_rng(43).standard_normal((n, 4)))
                np.testing.assert_allclose(np.linalg.eigvalsh(dense), spectrum, atol=1e-12, rtol=0)

    def test_validation_uses_requested_spectrum_and_inherited_limits(self):
        spec = {"family": "grid", "grid": [5, 7], "k": 4}
        matrix, _, spectrum = make_problem(spec, 42, 43)
        values, vectors = np.linalg.eigh(matrix.toarray())
        limits = read_json(BASELINE_CONFIG)["independent_validation"]
        passing = validate(matrix, values[:4], vectors[:, :4], spectrum, 4, limits)
        wrong_pairs = validate(matrix, values[1:5], vectors[:, 1:5], spectrum, 4, limits)
        self.assertEqual(passing["validation_status"], "PASS")
        self.assertEqual(wrong_pairs["validation_status"], "FAIL")
        self.assertLess(wrong_pairs["maximum_absolute_residual"], 1e-12)
        self.assertGreater(wrong_pairs["maximum_absolute_eigenvalue_error"], 1e-5)

    def test_time_summary_retains_failures_and_excludes_warmup(self):
        records = [
            {"phase": "warmup", "status": "ERROR"},
            {"phase": "measurement", "status": "INVALID"},
            {"phase": "measurement", "status": "VALID", "time_to_valid_solution_seconds": 2,
             "solver_wall_seconds": 1},
        ]
        result = summarize("sample", records)
        self.assertEqual(result["statuses"], {"INVALID": 1, "VALID": 1})
        self.assertEqual(result["time_to_valid_solution_seconds"]["median"], 2)
        self.assertIsNone(summarize("failing", records[:2])["solver_wall_seconds"])

    def test_raw_gaussian_kernel_and_padded_block(self):
        spec = {"family": "gaussian", "dimension": 24, "features": 8, "k": 3, "block": 5}
        matrix, x, spectrum = make_problem(spec, 42, 43)
        points = np.random.default_rng(42).random((24, 8))
        expected = np.exp(-np.linalg.norm(points[0] - points[1]) ** 2 / 2)
        self.assertAlmostEqual(matrix[0, 1], expected)
        np.testing.assert_array_equal(np.diag(matrix), np.ones(24))
        self.assertEqual(x.shape, (24, 5))
        values, vectors = np.linalg.eigh(matrix)
        np.testing.assert_allclose(spectrum, values, atol=1e-12, rtol=0)
        result = validate(
            matrix, values[:3], vectors[:, :3], spectrum, 3,
            read_json(BASELINE_CONFIG)["independent_validation"],
        )
        self.assertEqual(result["validation_status"], "PASS")

    def test_larger_profiles_inherit_settings_and_require_single_case(self):
        keys = ("native_tolerance", "maximum_iterations", "precision", "method", "repetitions", "warmups")
        pilot = load_profile("pilot")
        for profile in ("gaussian", "laplacian"):
            cfg = load_profile(profile)
            for key in keys:
                self.assertEqual(cfg[key], pilot[key])
            with patch("gpu_performance.run.run") as run, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["--config", profile, "unused-output"])
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()

    def test_dry_run_uses_snapshot_and_never_dispatches_cuda(self):
        stream = StringIO()
        with patch("gpu_performance.run.run") as run, redirect_stdout(stream):
            status = main(["--config", "gaussian", "--case", "gaussian-1024-k5",
                           "--dry-run", "--available-vram-mib", "100"])
        self.assertEqual(status, 0)
        run.assert_not_called()
        data = json.loads(stream.getvalue())
        estimate = data["cases"]["gaussian-1024-k5"]
        self.assertEqual(estimate["matrix_bytes"], 8 * 1024**2)
        self.assertEqual(estimate["block"], 8)
        self.assertFalse(estimate["fits_supplied_snapshot"])

    def test_gpu_preflight_skip_does_not_invoke_solver(self):
        torch = Mock()
        torch.cuda.mem_get_info.return_value = (128, 1024)
        row = attempt(torch, "cuda:0", {"id": "test", "k": 1}, {}, {}, (None, None, None),
                      {"vram_preflight_bytes": 512}, "measurement", 1, None)
        self.assertEqual(row["status"], "SKIP")
        self.assertIsNone(row["time_to_valid_solution_seconds"])
        self.assertEqual(row["warnings"], [])
        torch.lobpcg.assert_not_called()
