import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import run_cpu_lobpcg as pilot
from gpu_baseline.common import load_inputs, read_json, sha256, write_json
from gpu_baseline.prepare import prepare
from gpu_baseline.validate import validate_run


class GPUBaselineFileTests(unittest.TestCase):
    def test_fixture_matches_pilot_inputs_and_thresholds(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs"
            cases = prepare(inputs)
            config = read_json(inputs / "manifest.json")["config"]
            limits = config["independent_validation"]
            self.assertEqual(limits["maximum_absolute_residual"], pilot.PILOT_RESIDUAL_THRESHOLD)
            self.assertEqual(limits["maximum_absolute_eigenvalue_error"], pilot.PILOT_EIGENVALUE_THRESHOLD)
            self.assertEqual(limits["orthogonality_error_frobenius"], pilot.PILOT_ORTHOGONALITY_THRESHOLD)
            self.assertIsNone(limits["backward_error_limit"])
            self.assertIsNone(limits["subspace_error_limit"])
            self.assertEqual(config["cpu_pilot_solver"]["tolerance"], pilot.SOLVER_TOLERANCE)
            self.assertEqual(config["cpu_pilot_solver"]["maximum_iterations"], pilot.MAX_ITERATIONS)
            self.assertEqual(
                [case["id"] for case in cases],
                [f"{kind}-{seed}" for kind in pilot.MATRIX_TYPES for seed in pilot.INITIALIZATION_SEEDS],
            )
            for case in cases:
                matrix, initial = load_inputs(inputs, case, config)
                expected = pilot.make_matrix(case["matrix_type"], n=pilot.N, seed=pilot.MATRIX_SEED)
                if case["cpu_layout"] == "csr":
                    expected = expected.toarray()
                np.testing.assert_array_equal(matrix, expected)
                np.testing.assert_array_equal(initial, np.random.default_rng(
                    case["initialization_seed"]
                ).standard_normal((pilot.N, pilot.K)))

    def test_validator_recomputes_metrics_and_checks_export_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, run = root / "inputs", root / "run"
            case = prepare(inputs)[0]
            run.mkdir()
            case_id = case["id"]
            export = run / f"{case_id}.npz"
            write_json(run / "run.json", {
                "input_manifest_sha256": sha256(inputs / "manifest.json"),
                "cases": [case_id],
            })
            vectors = np.eye(pilot.N)[:, :pilot.K]
            for offset, expected in ((0, "PASS"), (2e-7, "FAIL")):
                np.savez(export, eigenvalues=np.arange(1.0, 4.0) + offset, eigenvectors=vectors)
                write_json(run / f"{case_id}.json", {
                    "case_id": case_id, "status": "returned", "native_converged": True,
                    "input_sha256": case["input_sha256"], "output_sha256": sha256(export),
                })
                row, = validate_run(inputs, run)
                self.assertEqual(row["validation_status"], expected)
                self.assertTrue(row["native_converged"])
                self.assertAlmostEqual(row["maximum_absolute_residual"], offset)
                self.assertAlmostEqual(row["maximum_backward_error"], offset / (101 + offset))
                self.assertEqual(row["matrix_2_norm"], 100.0)
                self.assertEqual(row["sin_largest_principal_angle"], 0.0)
            export.write_bytes(b"changed")
            row, = validate_run(inputs, run)
            self.assertEqual(row["validation_status"], "ERROR")
            self.assertIn("digest mismatch", row["error"])
