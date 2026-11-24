from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from scipy import sparse

from gpu_valid_baseline.run import attempt, cpu_reference, summarize
from gpu_valid_baseline.trace import summarize_trace


class ValidBaselineTests(unittest.TestCase):
    def test_reference_matches_dense_kronecker_sum(self):
        a = sparse.diags((-1.0, 2.0, -1.0), (-1, 0, 1), shape=(5, 5))
        b = sparse.diags((-1.0, 2.0, -1.0), (-1, 0, 1), shape=(7, 7))
        np.testing.assert_allclose(cpu_reference([5, 7]), np.linalg.eigvalsh(
            sparse.kronsum(a, b).toarray()), atol=1e-13, rtol=0)

    def test_benchmark_preserves_invalid_timings_and_profile_excludes_them(self):
        torch = Mock()
        torch.no_grad.side_effect = nullcontext
        device = "cuda:0"
        torch.cuda.mem_get_info.return_value = 1024, 2048
        values, vectors = Mock(device=device), Mock(device=device)
        values.cpu.return_value.numpy.return_value = np.array([1.0])
        vectors.cpu.return_value.numpy.return_value = np.array([[1.0], [0.0]])

        def solve(*args, **kwargs):
            self.assertEqual(kwargs["niter"], 900)
            self.assertEqual(kwargs["tol"], 5e-9)
            self.assertFalse(kwargs["largest"])
            self.assertNotIn("iK", kwargs)
            kwargs["tracker"](SimpleNamespace(ivars={"istep": 900, "converged_count": 0}))
            return values, vectors

        torch.lobpcg.side_effect = solve
        cfg = {"requested": 1, "largest": False, "method": "ortho",
               "native_tolerance": 5e-9, "maximum_iterations": 900}
        evidence = {"vram_preflight_bytes": 256, "acceptance_limits": {
            "maximum_absolute_residual": 1e-7, "maximum_absolute_eigenvalue_error": 1e-5,
            "orthogonality_error_frobenius": 1e-8,
        }}
        problem = sparse.diags([1.0, 2.0], format="csr"), np.ones((2, 1)), np.array([1.0, 2.0])
        row, _ = attempt(torch, device, cfg, evidence, problem, "measurement", 1)
        self.assertEqual(row["status"], "INVALID", row)
        self.assertEqual(row["validation"]["validation_status"], "PASS")
        self.assertEqual(row["native_termination"], "ITERATION_LIMIT")
        self.assertIsNone(row["time_to_valid_solution_seconds"])
        self.assertIn("solver_wall_seconds", row)
        self.assertIn("validation_seconds", row)
        self.assertEqual(torch.cuda.synchronize.call_count, 4)
        self.assertIsNone(summarize([row])["solver_wall_seconds"])

        profile, _ = attempt(torch, device, cfg, evidence, problem, "capture", 1)
        self.assertNotIn("solver_wall_seconds", profile)
        valid = dict(row, status="VALID", iterations=462, time_to_valid_solution_seconds=2.0,
                     time_to_valid_solution_plus_shared_setup_seconds=2.5)
        warmup = dict(valid, phase="warmup", time_to_valid_solution_seconds=99.0)
        summary = summarize([row, valid, warmup, profile])
        self.assertEqual(summary["statuses"], {"INVALID": 1, "VALID": 1})
        self.assertEqual(summary["valid_iterations"], [462])
        self.assertEqual(summary["time_to_valid_solution_seconds"]["median"], 2.0)
        self.assertEqual(summary["time_to_valid_solution_plus_shared_setup_seconds"]["median"], 2.5)

    def test_trace_uses_kernel_and_runtime_events_separately(self):
        result = summarize_trace([
            {"ph": "X", "cat": "kernel", "name": "kernel1", "dur": 4.25},
            {"ph": "X", "cat": "kernel", "name": "kernel1", "dur": 2.5},
            {"ph": "X", "cat": "cuda_runtime", "name": "cudaDeviceSynchronize", "dur": 20},
            {"ph": "X", "cat": "cpu_op", "name": "synchronize", "dur": 100},
            {"ph": "i", "name": "[memory]", "args": {"Device Type": 1}},
            {"ph": "i", "name": "[memory]", "args": {"Device Type": 0}},
        ])
        self.assertEqual(result["kernels"], [{"name": "kernel1", "calls": 2, "sum_us": 6.75}])
        self.assertEqual(result["cuda_synchronization_calls"]["cudaDeviceSynchronize"]["sum_us"], 20)
        self.assertEqual(result["memory_events"], 2)
        self.assertEqual(result["gpu_memory_events"], 1)
