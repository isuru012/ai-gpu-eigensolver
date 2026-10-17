"""Experiment 01: reproducible CPU LOBPCG pilot.

Run from the repository root: python -m benchmarks.run_cpu_lobpcg
Timing covers only scipy.sparse.linalg.lobpcg (including warning capture).
The dense NumPy reference, matrix generation, initialization, and validation are
outside the timer. Absolute residuals are Euclidean norms of A v_i - lambda_i v_i;
orthogonality error is the Frobenius norm of V.T V - I. Pilot thresholds are
provisional, not general claims about solver accuracy.

solver_converged means all returned absolute residuals meet the requested solver
tolerance; SciPy warnings are recorded independently, even when that is true.
validation_status additionally requires eigenvalue and orthogonality checks.
Seeds reproduce inputs; timings and floating-point results can vary by machine,
BLAS implementation, thread settings, and library version. This is a single-call
pilot per seed, with no warm-up, repetitions, or performance optimization.
"""

import csv
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import scipy
from scipy.sparse import issparse
from scipy.sparse.linalg import lobpcg

from benchmarks.matrix_cases import make_matrix

MATRIX_TYPES = ("separated", "clustered", "rotated", "laplacian")
INITIALIZATION_SEEDS = (42, 43, 44)
N = 100
MATRIX_SEED = 42
K = 3
SOLVER_TOLERANCE = 1e-7
MAX_ITERATIONS = 300
# Provisional pilot validation thresholds, independent of solver configuration.
PILOT_EIGENVALUE_THRESHOLD = 1e-5
PILOT_RESIDUAL_THRESHOLD = 1e-7
PILOT_ORTHOGONALITY_THRESHOLD = 1e-8
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "cpu_lobpcg_pilot.csv"


def run_case(matrix_type, initialization_seed):
    """Return one record, preserving warnings and ordinary execution failures."""
    record = {
        "matrix_type": matrix_type,
        "matrix_dimension": N,
        "matrix_seed": MATRIX_SEED,
        "initialization_seed": initialization_seed,
        "requested_eigenpairs": K,
        "requested_solver_tolerance": SOLVER_TOLERANCE,
        "maximum_iterations": MAX_ITERATIONS,
        "execution_time_seconds": None,
        "maximum_absolute_eigenvalue_error": None,
        "maximum_absolute_residual_norm": None,
        "orthogonality_error": None,
        "solver_status": "not_started",
        "solver_converged": None,
        "convergence_warning_count": 0,
        "warnings": "[]",
        "failure_stage": "",
        "solver_failure": "",
        "failure": "",
        "validation_status": "FAIL",
        "threshold_scope": "provisional_pilot",
        "pilot_eigenvalue_error_threshold": PILOT_EIGENVALUE_THRESHOLD,
        "pilot_absolute_residual_threshold": PILOT_RESIDUAL_THRESHOLD,
        "pilot_orthogonality_error_threshold": PILOT_ORTHOGONALITY_THRESHOLD,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    stage = "preparation"
    captured = []
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            matrix = make_matrix(matrix_type, n=N, seed=MATRIX_SEED)
            dense = matrix.toarray() if issparse(matrix) else np.asarray(matrix)
            reference_values, _ = np.linalg.eigh(dense)
            reference_values = reference_values[:K]
            initial = np.random.default_rng(initialization_seed).standard_normal((N, K))
            stage = "solver"
            record["solver_status"] = "running"
            start = perf_counter()
            try:
                eigenvalues, eigenvectors = lobpcg(
                    matrix, initial, largest=False,
                    tol=SOLVER_TOLERANCE, maxiter=MAX_ITERATIONS,
                )
            finally:
                record["execution_time_seconds"] = perf_counter() - start
            record["solver_status"] = "completed"
            stage = "validation"
            order = np.argsort(eigenvalues)
            eigenvalues = np.asarray(eigenvalues)[order]
            eigenvectors = np.asarray(eigenvectors)[:, order]
            if eigenvalues.shape != (K,) or eigenvectors.shape != (N, K):
                raise ValueError("LOBPCG returned unexpected eigenpair dimensions")
            eigenvalue_error = float(np.max(np.abs(eigenvalues - reference_values)))
            residual = float(np.max(np.linalg.norm(
                matrix @ eigenvectors - eigenvectors * eigenvalues, axis=0,
            )))
            orthogonality = float(np.linalg.norm(
                eigenvectors.T @ eigenvectors - np.eye(K), ord="fro",
            ))
            record.update(
                maximum_absolute_eigenvalue_error=eigenvalue_error,
                maximum_absolute_residual_norm=residual,
                orthogonality_error=orthogonality,
                solver_converged=bool(np.isfinite(residual) and residual <= SOLVER_TOLERANCE),
            )
            metrics = (eigenvalue_error, residual, orthogonality)
            passed = bool(
                np.all(np.isfinite(metrics))
                and eigenvalue_error <= PILOT_EIGENVALUE_THRESHOLD
                and residual <= PILOT_RESIDUAL_THRESHOLD
                and orthogonality <= PILOT_ORTHOGONALITY_THRESHOLD
            )
            record["validation_status"] = "PASS" if passed else "FAIL"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        record.update(failure_stage=stage, failure=failure)
        if stage == "solver":
            record.update(solver_status="failed", solver_failure=failure, solver_converged=False)
    finally:
        warning_records = [
            {"category": w.category.__name__, "message": str(w.message)}
            for w in captured
        ]
        record["warnings"] = json.dumps(warning_records)
        # SciPy LOBPCG reports nonconvergence through these warning messages.
        record["convergence_warning_count"] = sum(
            "not reaching the requested tolerance" in w["message"]
            for w in warning_records
        )
        if warning_records and record["solver_status"] == "completed":
            record["solver_status"] = "completed_with_warnings"
    return record


def run_pilot(output_path=DEFAULT_OUTPUT):
    """Execute all 12 runs and write every record, including failures, to CSV."""
    records = [run_case(kind, seed) for kind in MATRIX_TYPES for seed in INITIALIZATION_SEEDS]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


def main():
    records = run_pilot()
    print("Provisional pilot thresholds: eigenvalue error <= 1e-5; "
          "absolute residual <= 1e-7; orthogonality (Frobenius) <= 1e-8")
    print("Matrix      Seed   Time (s)    Eigenvalue error  Max residual  Orthogonality  Converged  Validation")
    for row in records:
        def metric(key):
            value = row[key]
            return "N/A" if value is None else f"{value:.6e}"
        print(f"{row['matrix_type']:11} {row['initialization_seed']:4} "
              f"{metric('execution_time_seconds'):>12} "
              f"{metric('maximum_absolute_eigenvalue_error'):>16} "
              f"{metric('maximum_absolute_residual_norm'):>13} "
              f"{metric('orthogonality_error'):>13} "
              f"{str(row['solver_converged']):>10}  {row['validation_status']}")
        for warning in json.loads(row["warnings"]):
            print(f"  {warning['category']}: {warning['message']}")
        if row["failure"]:
            print(f"  FAILURE ({row['failure_stage']}): {row['failure']}")
    passed = sum(row["validation_status"] == "PASS" for row in records)
    failures = sum(bool(row["failure"]) for row in records)
    print(f"Validation: {passed}/{len(records)} PASS; execution failures: {failures}")
    print(f"Saved: {DEFAULT_OUTPUT}")
    return 0 if passed == len(records) and failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
