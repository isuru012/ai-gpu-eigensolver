import unittest

import numpy as np
from scipy.sparse import issparse

from benchmarks.matrix_cases import make_matrix


class MatrixCaseTests(unittest.TestCase):
    def test_symmetric_matrices_have_the_expected_spectra(self):
        n = 16
        separated = np.arange(1, n + 1, dtype=float)
        clustered = separated.copy()
        clustered[:5] = 1 + 1e-5 * np.arange(5)
        laplacian = 4 * np.sin(np.pi * separated / (2 * (n + 1))) ** 2

        for kind, expected in (
            ("separated", separated),
            ("clustered", clustered),
            ("rotated", separated),
            ("laplacian", laplacian),
        ):
            with self.subTest(kind=kind):
                matrix = make_matrix(kind, n=n, seed=42)
                self.assertEqual(issparse(matrix), kind != "rotated")
                dense = matrix.toarray() if issparse(matrix) else matrix
                self.assertEqual(dense.shape, (n, n))
                self.assertEqual(dense.dtype, np.float64)
                np.testing.assert_allclose(dense, dense.T, rtol=0, atol=1e-12)
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(dense), expected, rtol=0, atol=1e-12
                )

    def test_rotated_matrix_repeats_for_the_same_matrix_seed(self):
        first = make_matrix("rotated", n=16, seed=42)
        np.testing.assert_array_equal(first, make_matrix("rotated", n=16, seed=42))
        self.assertFalse(np.allclose(first, make_matrix("rotated", n=16, seed=43)))
