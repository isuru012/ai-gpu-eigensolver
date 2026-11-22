import importlib.util
import unittest

import numpy as np

from gpu_convergence.analysis import grid_reference, grid_subspace_metrics, neumann3
from gpu_convergence.run import Tracker
from gpu_performance.cases import make_problem


class ConvergenceDiagnosticsTests(unittest.TestCase):
    def test_partial_repeated_eigenspace_is_rotation_invariant(self):
        grid = [5, 5]
        _, first, end, _, basis = grid_reference(grid, 2)
        self.assertEqual((first, end), (1, 3))
        rotated = (basis[:, 1] + basis[:, 2]) / np.sqrt(2)
        result = grid_subspace_metrics(grid, np.column_stack((basis[:, 0], rotated)))
        self.assertTrue(result["cut_splits_cluster"])
        self.assertIsNone(result["sin_largest_principal_angle"])
        self.assertLess(result["returned_outside_enclosing_reference_norm"], 1e-12)
        self.assertLess(result["strictly_lower_reference_outside_returned_norm"], 1e-12)
        closed = grid_subspace_metrics(grid, basis)
        self.assertFalse(closed["cut_splits_cluster"])
        self.assertLess(closed["sin_largest_principal_angle"], 1e-12)

    def test_neumann_polynomial_matches_analytic_grid_spectrum(self):
        matrix, _, spectrum = make_problem({"family": "grid", "grid": [5, 7], "k": 2}, 42, 43)
        inverse = neumann3(matrix)
        np.testing.assert_allclose(inverse.toarray(), inverse.T.toarray())
        expected = sum((1 - spectrum / 8) ** degree for degree in range(4)) / 8
        np.testing.assert_allclose(np.linalg.eigvalsh(inverse.toarray()), np.sort(expected), atol=1e-14)
        self.assertLessEqual(inverse.nnz, 25 * matrix.shape[0])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional for CPU-only tests")
    def test_tracker_records_first_periodic_and_terminal_samples_on_cpu(self):
        import torch

        device = torch.device("cpu")
        matrix = torch.diag(torch.arange(1, 25, dtype=torch.float64))
        x = torch.tensor(np.random.default_rng(43).standard_normal((24, 3)))
        tracker = Tracker(torch, device, 3, 4, 3, 1e-15, 2)
        values, _ = torch.lobpcg(matrix, k=2, X=x, largest=False, niter=4, tol=1e-15,
                                  method="ortho", tracker=tracker)
        history = tracker.history()
        self.assertEqual([row["iteration"] for row in history], [1, 3, 4])
        self.assertEqual(len(history[-1]["absolute_residuals"]), 3)
        np.testing.assert_allclose(history[-1]["ritz_values"][:2], values.numpy())
