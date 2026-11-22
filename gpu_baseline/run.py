"""Run the pinned upstream torch.lobpcg on the archived input arrays."""

import argparse
from importlib.metadata import distributions
import math
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import warnings

import numpy as np

from gpu_baseline.common import load_inputs, read_json, sha256, write_json


def command_output(*command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    return {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def environment(torch, device):
    info = {
        "device": str(device),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_git_version": torch.version.git_version,
        "torch_cuda_build": torch.version.cuda,
        "torch_build": torch.__config__.show(),
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
        "thread_count": torch.get_num_threads(),
        "environment_variables": {
            name: os.environ.get(name) for name in (
                "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            )
        },
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=props.name,
            gpu_uuid=str(props.uuid),
            gpu_compute_capability=[props.major, props.minor],
            gpu_total_memory_bytes=props.total_memory,
            nvidia_smi=command_output("nvidia-smi"),
            nvidia_smi_devices=command_output(
                "nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv"
            ),
            nvcc=command_output("nvcc", "--version"),
        )
    return info


def solve_case(torch, device, input_dir, case, config, output_dir):
    steps = []
    last = {}
    record = {"case_id": case["id"], "input_sha256": case["input_sha256"]}
    k = config["requested_eigenpairs"]
    solver = config["gpu_solver"]
    is_cuda = device.type == "cuda"

    def track(worker):
        count = worker.ivars["converged_count"]
        steps.append({"step": worker.ivars["istep"], "converged_prefix": count})
        last["criterion"] = worker.tvars["rerr"]
        last["a_norm_estimate"] = worker.fvars["A_norm"]
        last["b_norm_estimate"] = worker.fvars["B_norm"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            matrix, initial = load_inputs(input_dir, case, config)
            if case["torch_layout"] == "coo":
                row, col = np.nonzero(matrix)
                matrix = torch.sparse_coo_tensor(
                    np.stack((row, col)), matrix[row, col], size=matrix.shape, device=device,
                ).coalesce()
            else:
                matrix = torch.as_tensor(matrix, device=device)
            initial = torch.as_tensor(initial, device=device)
            if is_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                record["allocated_before_solve_bytes"] = torch.cuda.memory_allocated(device)
                record["reserved_before_solve_bytes"] = torch.cuda.memory_reserved(device)
            start = perf_counter()
            try:
                with torch.no_grad():
                    values, vectors = torch.lobpcg(
                        matrix, k=k, X=initial, largest=False,
                        niter=solver["maximum_iterations"], tol=solver["tolerance"],
                        method=solver["method"], tracker=track,
                    )
                if is_cuda:
                    torch.cuda.synchronize(device)
            finally:
                record["solver_wall_seconds"] = perf_counter() - start
                if is_cuda:
                    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            if values.device != device or vectors.device != device:
                raise RuntimeError("Solver returned eigenpairs on an unexpected device")
            native_residuals = last.pop("criterion").cpu().numpy()
            record.update(
                last, iterations=steps[-1]["step"],
                native_residuals=[float(x) if np.isfinite(x) else None for x in native_residuals],
                native_converged=steps[-1]["converged_prefix"] >= k,
            )
            path = output_dir / f"{case['id']}.npz"
            np.savez_compressed(path, eigenvalues=values.cpu().numpy(), eigenvectors=vectors.cpu().numpy())
            record.update(status="returned", output_sha256=sha256(path))
        except Exception as error:
            record.update(status="error", error=f"{type(error).__name__}: {error}")
    record["termination"] = (
        "error" if record["status"] == "error" else
        "native_converged" if record["native_converged"] else
        "iteration_limit" if record["iterations"] == solver["maximum_iterations"] else "unknown"
    )
    record["iteration_trace"] = steps
    record["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
    return record


def run(input_dir, output_dir, device_name, case_id=None, profile_path=None):
    import torch

    manifest_path = input_dir / "manifest.json"
    manifest = read_json(manifest_path)
    config = manifest["config"]
    profile = read_json(profile_path) if profile_path is not None else None
    if profile is not None:
        tolerance = profile["native_tolerance"]
        if not math.isfinite(tolerance) or not 0 < tolerance <= config["gpu_solver"]["tolerance"]:
            raise ValueError("Profile must supply a positive native tolerance at least as strict as v1")
        config = {**config, "gpu_solver": {**config["gpu_solver"], "tolerance": tolerance}}
    device = torch.device(device_name)
    if str(torch.__version__) != config["gpu_solver"]["version"]:
        raise RuntimeError(f"Expected {config['gpu_solver']['version']}, found {torch.__version__}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable")
    cases = [case for case in manifest["cases"] if case_id is None or case["id"] == case_id]
    if not cases:
        raise ValueError(f"Unknown case {case_id}")
    output_dir.mkdir(parents=True)
    write_json(output_dir / "run.json", {
        "input_manifest_sha256": sha256(manifest_path),
        "environment": environment(torch, device),
        "cases": [case["id"] for case in cases],
        "solver": config["gpu_solver"],
        "solver_profile": profile,
    })
    errors = 0
    for case in cases:
        record = solve_case(torch, device, input_dir, case, config, output_dir)
        write_json(output_dir / f"{case['id']}.json", record)
        print(case["id"], record["termination"])
        errors += record["status"] == "error"
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    parser.add_argument("--case", help="Run one case by ID, for example separated-42")
    parser.add_argument("--solver-profile", type=Path, help="A separate native tolerance profile")
    args = parser.parse_args()
    return run(args.inputs, args.output, args.device, args.case, args.solver_profile)


if __name__ == "__main__":
    raise SystemExit(main())
