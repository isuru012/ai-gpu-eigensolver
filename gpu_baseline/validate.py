"""Independently validate exported eigenpairs on the CPU with NumPy and SciPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from gpu_baseline.common import load_inputs, read_json, sha256, write_json
from validation.backward_error import standard_backward_errors
from validation.eigenpair_checks import absolute_residuals, orthogonality_error


def validate_eigenpairs(matrix, eigenvalues, eigenvectors, k, limits, cpu_layout):
    n = matrix.shape[0]
    if eigenvalues.shape != (k,) or eigenvectors.shape != (n, k):
        raise ValueError("Unexpected eigenpair dimensions")
    if any(array.dtype != np.float64 or not np.isfinite(array).all()
           for array in (eigenvalues, eigenvectors)):
        raise ValueError("Eigenpairs must be finite float64 arrays")
    order = np.argsort(eigenvalues)
    values, vectors = eigenvalues[order], eigenvectors[:, order]
    ref_values, ref_vectors = np.linalg.eigh(matrix)
    ref_subspace = ref_vectors[:, :k]
    matrix_norm = float(np.linalg.svd(matrix, compute_uv=False)[0])
    operator = csr_matrix(matrix) if cpu_layout == "csr" else matrix
    residuals = absolute_residuals(operator, values, vectors)
    eta = standard_backward_errors(operator, values, vectors, matrix_norm)
    eigenvalue_errors = np.abs(values - ref_values[:k])
    orthogonality = float(orthogonality_error(vectors))
    metrics = (float(residuals.max()), float(eigenvalue_errors.max()), orthogonality)
    passed = bool(
        np.isfinite(metrics).all()
        and metrics[0] <= limits["maximum_absolute_residual"]
        and metrics[1] <= limits["maximum_absolute_eigenvalue_error"]
        and metrics[2] <= limits["orthogonality_error_frobenius"]
    )
    subspace_error = None
    if np.linalg.matrix_rank(vectors) == k:
        basis, _ = np.linalg.qr(vectors)
        subspace_error = float(np.linalg.norm(
            basis - ref_subspace @ (ref_subspace.T @ basis), ord=2
        ))
    return {
        "absolute_residuals": residuals.tolist(),
        "maximum_absolute_residual": metrics[0],
        "matrix_2_norm": matrix_norm,
        "backward_errors": eta.tolist(),
        "maximum_backward_error": float(eta.max()),
        "absolute_eigenvalue_errors": eigenvalue_errors.tolist(),
        "maximum_absolute_eigenvalue_error": metrics[1],
        "orthogonality_error_frobenius": orthogonality,
        "sin_largest_principal_angle": subspace_error,
        "reference_gap_at_k": float(ref_values[k] - ref_values[k - 1]) if k < n else None,
        "validation_status": "PASS" if passed else "FAIL",
    }


def validate_run(input_dir, run_dir):
    manifest_path = input_dir / "manifest.json"
    manifest = read_json(manifest_path)
    config = manifest["config"]
    run_info = read_json(run_dir / "run.json")
    if run_info["input_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("Run and input manifest digests do not match")
    cases = {case["id"]: case for case in manifest["cases"]}
    limits = config["independent_validation"]
    if (limits["backward_error_limit"] is not None or limits["subspace_error_limit"] is not None):
        raise ValueError("Schema 1 leaves backward-error and subspace acceptance unresolved")
    results = []
    for case_id in run_info["cases"]:
        row = {"case_id": case_id}
        try:
            case = cases[case_id]
            record = read_json(run_dir / f"{case_id}.json")
            row["native_converged"] = record.get("native_converged")
            if record["status"] != "returned":
                raise ValueError(record["error"])
            if record["case_id"] != case_id or record["input_sha256"] != case["input_sha256"]:
                raise ValueError("Solver record does not match the input case")
            path = run_dir / f"{case_id}.npz"
            if sha256(path) != record["output_sha256"]:
                raise ValueError("Eigenpair export digest mismatch")
            matrix, _ = load_inputs(input_dir, case, config)
            with np.load(path, allow_pickle=False) as pairs:
                row.update(validate_eigenpairs(
                    matrix, pairs["eigenvalues"], pairs["eigenvectors"],
                    config["requested_eigenpairs"], limits, case["cpu_layout"],
                ))
            json.dumps(row, allow_nan=False)
        except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as error:
            row = {"case_id": case_id, "validation_status": "ERROR", "error": str(error)}
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    results = validate_run(args.inputs, args.run)
    write_json(args.run / "validation.json", results)
    for row in results:
        print(row["case_id"], row["validation_status"], row.get("error", ""))
    return 2 if any(row["validation_status"] == "ERROR" for row in results) else int(
        any(row["validation_status"] == "FAIL" for row in results)
    )


if __name__ == "__main__":
    raise SystemExit(main())
