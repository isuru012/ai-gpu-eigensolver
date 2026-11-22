"""Reproduce the pilot and write separate backward-error and iteration diagnostics."""

import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import warnings

import numpy as np
from scipy.sparse import issparse

from benchmarks import run_cpu_lobpcg as pilot
from validation.backward_error import standard_backward_errors
from validation.eigenpair_checks import (
    absolute_residuals,
    max_eigenvalue_error,
    orthogonality_error,
)


OUTPUT_DIR = pilot.DEFAULT_OUTPUT.parent
SUMMARY_FILENAME = "cpu_lobpcg_backward_error.csv"
HISTORY_FILENAME = "cpu_lobpcg_clustered_seed43_history.csv"
ITERATION_TRACE = re.compile(
    r"^iteration (\d+)\ncurrent block size: (\d+)\neigenvalue\(s\):\n"
    r"\[[^\]]+\]\nresidual norm\(s\):\n\[([^\]]+)\]",
    re.MULTILINE,
)


def diagnose_case(kind, seed):
    # The ordinary pilot supplies validation decisions and production warnings.
    original = pilot.run_case(kind, seed)
    if original["failure"]:
        raise RuntimeError(original["failure"])

    n = pilot.N
    matrix = pilot.make_matrix(kind, n=n, seed=pilot.MATRIX_SEED)
    dense = matrix.toarray() if issparse(matrix) else matrix
    matrix_norm = float(np.linalg.svd(dense, compute_uv=False)[0])
    reference_norm = 4 * np.cos(np.pi / (2 * (n + 1))) ** 2 if kind == "laplacian" else n
    np.testing.assert_allclose(matrix_norm, reference_norm, rtol=1e-12, atol=0)

    initial = np.random.default_rng(seed).standard_normal((n, pilot.K))
    trace = StringIO()
    with warnings.catch_warnings(record=True) as captured, redirect_stdout(trace):
        warnings.simplefilter("always")
        values, vectors, history = pilot.lobpcg(
            matrix, initial, largest=False, tol=pilot.SOLVER_TOLERANCE,
            maxiter=pilot.MAX_ITERATIONS, verbosityLevel=1, retResidualNormsHistory=True,
        )

    history = np.asarray(history)
    loop = [
        (int(index), int(active), [float(value) for value in residuals.split()])
        for index, active, residuals in ITERATION_TRACE.findall(trace.getvalue())
    ]
    if not loop or [index for index, _, _ in loop] != list(range(len(loop))):
        raise RuntimeError("Could not read consecutive iteration indices from SciPy")
    if history.ndim != 2 or history.shape[1] != pilot.K or len(history) < 2:
        raise RuntimeError("Unexpected SciPy residual history shape")

    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    residuals = absolute_residuals(matrix, values, vectors)
    reference_values = np.linalg.eigvalsh(dense)[:pilot.K]
    np.testing.assert_array_equal(residuals, json.loads(original["absolute_residual_norms"]))
    np.testing.assert_equal(
        max_eigenvalue_error(values, reference_values), original["maximum_absolute_eigenvalue_error"]
    )
    np.testing.assert_equal(orthogonality_error(vectors), original["orthogonality_error"])
    backward_errors = standard_backward_errors(matrix, values, vectors, matrix_norm)

    exit_index, exit_active, _ = loop[-1]
    original_warnings = json.loads(original["warnings"])
    verbose_warnings = [
        {"category": item.category.__name__, "message": str(item.message)}
        for item in captured
    ]
    if any(item not in verbose_warnings for item in original_warnings):
        raise RuntimeError("Verbose solve did not reproduce the pilot warnings")
    summary = {
        "matrix_type": kind,
        "initialization_seed": seed,
        "matrix_dimension": n,
        "matrix_seed": pilot.MATRIX_SEED,
        "requested_eigenpairs": pilot.K,
        "solver_tolerance": pilot.SOLVER_TOLERANCE,
        "maximum_iterations": pilot.MAX_ITERATIONS,
        # Index zero measures the initial Ritz block, before any loop update.
        "completed_updates": exit_index if exit_active == 0 else None,
        "loop_exit_index": exit_index,
        "active_block_size_at_exit": exit_active,
        "selected_iterate_index": len(history) - 2,
        "returned_history_entries": len(history),
        "matrix_2_norm": matrix_norm,
        "analytic_matrix_2_norm": reference_norm,
        "absolute_residual_norms": json.dumps(residuals.tolist()),
        "maximum_absolute_residual_norm": float(residuals.max()),
        "backward_errors": json.dumps(backward_errors.tolist()),
        "maximum_backward_error": float(backward_errors.max()),
        "maximum_absolute_eigenvalue_error": original["maximum_absolute_eigenvalue_error"],
        "orthogonality_error": original["orthogonality_error"],
        "warning_count": len(original_warnings),
        "warnings": original["warnings"],
        "additional_verbose_warning_count": len(verbose_warnings) - len(original_warnings),
        "solver_converged": original["solver_converged"],
        "validation_status": original["validation_status"],
        "numpy_version": original["numpy_version"],
        "scipy_version": original["scipy_version"],
    }
    return summary, loop, history


def history_records(loop, history):
    """Use the full-precision public history where available and the trace after it."""
    selected = len(history) - 2
    records = []
    for index, active, trace_residuals in loop:
        retained = index <= selected
        residuals = history[index].tolist() if retained else trace_residuals
        records.append({
            "stage": "iteration",
            "iteration_index": index,
            "active_block_size": active,
            "selected_iterate": index == selected,
            "residual_source": "returned_history" if retained else "rounded_verbose_trace",
            "absolute_residual_norms": json.dumps(residuals),
            "maximum_absolute_residual_norm": max(residuals),
        })
    records.append({
        "stage": "postprocessing",
        "iteration_index": None,
        "active_block_size": None,
        "selected_iterate": False,
        "residual_source": "returned_history",
        "absolute_residual_norms": json.dumps(history[-1].tolist()),
        "maximum_absolute_residual_norm": float(history[-1].max()),
    })
    return records


def write_records(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main(output_dir=OUTPUT_DIR):
    summaries = []
    for kind in pilot.MATRIX_TYPES:
        for seed in pilot.INITIALIZATION_SEEDS:
            summary, loop, history = diagnose_case(kind, seed)
            summaries.append(summary)
            if (kind, seed) == ("clustered", 43):
                clustered_history = history_records(loop, history)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_records(output_dir / SUMMARY_FILENAME, summaries)
    write_records(output_dir / HISTORY_FILENAME, clustered_history)
    print(f"Wrote {len(summaries)} cases to {output_dir / SUMMARY_FILENAME}")
    print(f"Wrote {len(clustered_history)} stages to {output_dir / HISTORY_FILENAME}")


if __name__ == "__main__":
    main()
