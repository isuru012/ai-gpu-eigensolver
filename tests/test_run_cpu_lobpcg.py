"""Small runner tests: python -m unittest discover -s tests -v."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.sparse import issparse

from benchmarks import run_cpu_lobpcg as runner


def exact_solver(matrix, initial, **kwargs):
    dense = matrix.toarray() if issparse(matrix) else matrix
    values, vectors = np.linalg.eigh(dense)
    return values[:runner.K], vectors[:, :runner.K]


class PilotRunnerTests(unittest.TestCase):
    def test_all_twelve_records_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pilot.csv"
            with patch.object(runner, "lobpcg", side_effect=exact_solver) as solver:
                records = runner.run_pilot(output)
            with output.open(newline="", encoding="utf-8") as stream:
                saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), 12)
        self.assertEqual(
            {(r["matrix_type"], r["initialization_seed"]) for r in records},
            {(kind, seed) for kind in runner.MATRIX_TYPES for seed in (42, 43, 44)},
        )
        self.assertTrue(all(r["validation_status"] == "PASS" for r in records))
        for call in solver.call_args_list:
            self.assertEqual(call.kwargs, {"largest": False, "tol": 1e-7, "maxiter": 300})
            self.assertEqual(call.args[1].shape, (100, 3))

    def test_warning_and_solver_failure_are_preserved(self):
        def failing_solver(*args, **kwargs):
            warnings.warn("not reaching the requested tolerance", UserWarning)
            raise RuntimeError("deliberate test failure")
        with patch.object(runner, "lobpcg", side_effect=failing_solver):
            row = runner.run_case("separated", 42)
        self.assertEqual(row["solver_status"], "failed")
        self.assertEqual(row["validation_status"], "FAIL")
        self.assertIn("deliberate test failure", row["solver_failure"])
        self.assertEqual(row["convergence_warning_count"], 1)
        self.assertEqual(len(json.loads(row["warnings"])), 1)
        self.assertIsNotNone(row["execution_time_seconds"])
        self.assertIsNone(row["maximum_absolute_residual_norm"])

    def test_solver_convergence_does_not_imply_validation(self):
        def wrong_eigenpairs(matrix, initial, **kwargs):
            # Exact eigenpairs, but not the requested three smallest.
            return np.arange(2.0, 5.0), np.eye(100)[:, 1:4]
        with patch.object(runner, "lobpcg", side_effect=wrong_eigenpairs):
            row = runner.run_case("separated", 42)
        self.assertTrue(row["solver_converged"])
        self.assertEqual(row["validation_status"], "FAIL")
        self.assertEqual(row["maximum_absolute_eigenvalue_error"], 1.0)

    def test_inputs_repeat_and_unconverged_results_remain_visible(self):
        inputs = []
        def unconverged_solver(matrix, initial, **kwargs):
            inputs.append(initial.copy())
            values, vectors = exact_solver(matrix, initial)
            warnings.warn("not reaching the requested tolerance", UserWarning)
            return values + 1e-4, vectors
        with patch.object(runner, "lobpcg", side_effect=unconverged_solver):
            first = runner.run_case("separated", 42)
            second = runner.run_case("separated", 42)
        np.testing.assert_array_equal(inputs[0], inputs[1])
        self.assertEqual(first["solver_status"], "completed_with_warnings")
        self.assertFalse(first["solver_converged"])
        self.assertEqual(first["validation_status"], "FAIL")
        self.assertEqual(first["maximum_absolute_residual_norm"], second["maximum_absolute_residual_norm"])
        self.assertEqual(first["convergence_warning_count"], 1)


if __name__ == "__main__":
    unittest.main()
