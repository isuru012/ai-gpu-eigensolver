import unittest

import numpy as np
from scipy.sparse import diags

from validation.backward_error import standard_backward_errors


class BackwardErrorTests(unittest.TestCase):
    def test_hand_computed_values_include_negative_and_zero_eigenvalues(self):
        matrix = diags([-4.0, 2.0], format="csr")
        values = [-3.0, 0.0, 2.0]
        vectors = np.array([[3.0, 0.0, 0.0], [0.0, 2.0, 5.0]])
        np.testing.assert_allclose(
            standard_backward_errors(matrix, values, vectors, 4.0),
            [1 / 7, 1 / 2, 0.0],
        )

    def test_matrix_and_vector_scaling_leave_backward_error_invariant(self):
        matrix = np.array([[3.0, 1.0], [1.0, 3.0]])
        values = np.array([2.5])
        vectors = np.array([[1.0], [2.0]])
        expected = np.sqrt(10.25) / (6.5 * np.sqrt(5))
        np.testing.assert_allclose(
            standard_backward_errors(matrix, values, vectors, 4.0), [expected]
        )
        np.testing.assert_allclose(
            standard_backward_errors(-8 * matrix, -8 * values, 3 * vectors, 32.0),
            [expected],
        )

    def test_undefined_denominator_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive denominator"):
            standard_backward_errors(np.eye(2), [1.0], np.zeros((2, 1)), 1.0)
        with self.assertRaisesRegex(ValueError, "positive denominator"):
            standard_backward_errors(np.zeros((2, 2)), [0.0], np.ones((2, 1)), 0.0)
