
import unittest
import numpy as np

from validation.eigenpair_checks import (
    absolute_residuals,
    normalized_residuals,
    orthogonality_error,
    validation_summary,
)


class EigenpairValidationTests(unittest.TestCase):

    def setUp(self):
        self.A = np.diag([1.0, 2.0, 3.0, 4.0])
        self.values = np.array([1.0, 2.0])
        self.vectors = np.eye(4)[:, :2]

    
    def test_infinite_eigenvalue_must_fail(self):
        wrong_values = np.array([1.0, np.inf])

        result = validation_summary(
            self.A,
            wrong_values,
            self.vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertFalse(result["passed"])

    def test_nan_eigenvector_must_fail(self):
        wrong_vectors = self.vectors.copy()
        wrong_vectors[0, 0] = np.nan

        result = validation_summary(
            self.A,
            self.values,
            wrong_vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertFalse(result["passed"])

    def test_invalid_eigenvector_dimensions(self):
        wrong_vectors = np.eye(3)[:, :2]

        with self.assertRaises((ValueError, IndexError)):
            validation_summary(
                self.A,
                self.values,
                wrong_vectors,
                reference_eigenvalues=self.values,
                residual_threshold=1e-7,
                orthogonality_threshold=1e-8,
                eigenvalue_threshold=1e-5,
            )

    
    def test_nan_eigenvalue_must_fail(self):
        wrong_values = np.array([1.0, np.nan])

        result = validation_summary(
            self.A,
            wrong_values,
            self.vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertFalse(
            result["passed"],
            "Validator must reject NaN eigenvalues"
        )


    def test_correct_eigenpairs_pass(self):
        result = validation_summary(
            self.A,
            self.values,
            self.vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertTrue(result["passed"])
        self.assertAlmostEqual(
            result["maximum_absolute_residual"], 0.0
        )

    def test_incorrect_eigenvalue_fails(self):
        wrong_values = np.array([1.0, 2.5])

        result = validation_summary(
            self.A,
            wrong_values,
            self.vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertFalse(result["passed"])

    def test_nonorthogonal_vectors_fail(self):
        wrong_vectors = np.column_stack([
            self.vectors[:, 0],
            self.vectors[:, 0],
        ])

        result = validation_summary(
            self.A,
            self.values,
            wrong_vectors,
            reference_eigenvalues=self.values,
            residual_threshold=1e-7,
            orthogonality_threshold=1e-8,
            eigenvalue_threshold=1e-5,
        )

        self.assertFalse(result["passed"])

    def test_residual_and_orthogonality_metrics(self):
        absolute = absolute_residuals(
            self.A, self.values, self.vectors
        )

        normalized = normalized_residuals(
            self.A, self.values, self.vectors
        )

        orthogonality = orthogonality_error(self.vectors)

        np.testing.assert_allclose(absolute, [0.0, 0.0])
        np.testing.assert_allclose(normalized, [0.0, 0.0])

        self.assertAlmostEqual(orthogonality, 0.0)


if __name__ == "__main__":
    unittest.main()
