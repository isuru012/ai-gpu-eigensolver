"""Benchmark or separately profile the validated 48-by-60 CUDA LOBPCG solve."""

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from time import perf_counter
import warnings

import numpy as np
import scipy
from scipy.linalg import eigvalsh_tridiagonal

from gpu_baseline.common import read_json, sha256, write_json
from gpu_baseline.run import command_output, environment
from gpu_convergence.run import load_problem
from gpu_performance.cases import validate
from gpu_performance.run import BASELINE_CONFIG, free_host_bytes
from gpu_valid_baseline.trace import export_profile


CONFIG = Path(__file__).with_name("config.json")
ARTIFACT_ROOT = Path("artifacts/gpu-valid-baseline")


def configuration():
    cfg = read_json(CONFIG)
    if cfg["profile"]["captures"] != 1:
        raise ValueError("The diagnostic profiler is configured for one capture per process")
    path = Path(cfg["diagnostic_result"])
    if sha256(path) != cfg["diagnostic_result_sha256"]:
        raise ValueError("Successful diagnostic result digest changed")
    evidence = read_json(path)
    for key in ("case", "input_sha256", "grid", "requested", "block", "torch_version",
                "method", "preconditioner", "native_tolerance", "maximum_iterations"):
        if cfg[key] != evidence[key]:
            raise ValueError(f"{key} differs from the successful diagnostic")
    gates = read_json(BASELINE_CONFIG)["independent_validation"]
    if (not evidence["native_converged"] or evidence["independent_validation"]["validation_status"] != "PASS"
            or evidence["last_completed_iteration"] != cfg["observed_diagnostic_stop"]
            or evidence["acceptance_limits"] != gates or cfg["largest"] or cfg["precision"] != "float64"):
        raise ValueError("The archived diagnostic does not establish the configured validated workload")
    return cfg, evidence


def cpu_reference(grid):
    def axis(side):
        return eigvalsh_tridiagonal(np.full(side, 2.0), np.full(side - 1, -1.0))

    nx, ny = grid
    return np.sort((axis(ny)[:, None] + axis(nx)).ravel())


def attempt(torch, device, cfg, evidence, problem, phase, index, mark=nullcontext):
    matrix, initial, spectrum = problem
    row = {"phase": phase, "attempt": index, "time_to_valid_solution_seconds": None}
    k = cfg["requested"]
    step, count = 0, 0

    def track(worker):
        nonlocal step, count
        step = worker.ivars["istep"]
        count = worker.ivars["converged_count"]

    memory_started = False
    pairs = None
    timed = phase != "capture"
    start = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            free, _ = torch.cuda.mem_get_info(device)
            row["free_device_bytes_before"] = free
            if free < evidence["vram_preflight_bytes"]:
                row.update(status="SKIP", reason="Insufficient free VRAM")
                return row, pairs
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            memory_started = True
            start = perf_counter()
            with mark("host_input_preparation"):
                coo = matrix.tocoo()
                indices = np.stack((coo.row, coo.col)).astype(np.int64, copy=False)
            before_upload = perf_counter()
            if timed:
                row["host_input_seconds"] = before_upload - start
            with mark("upload_and_device_layout"):
                operator = torch.sparse_coo_tensor(indices, coo.data, size=coo.shape,
                                                   device=device).coalesce()
                x = torch.as_tensor(initial, device=device)
                torch.cuda.synchronize(device)
            before_solver = perf_counter()
            if timed:
                row["upload_and_device_layout_seconds"] = before_solver - before_upload
            with mark("lobpcg_solve"), torch.no_grad():
                values, vectors = torch.lobpcg(
                    operator, X=x, k=k, largest=cfg["largest"], method=cfg["method"],
                    tol=cfg["native_tolerance"], niter=cfg["maximum_iterations"], tracker=track,
                )
                torch.cuda.synchronize(device)
            after_solver = perf_counter()
            if timed:
                row["solver_wall_seconds"] = after_solver - before_solver
            with mark("download_eigenpairs"):
                if values.device != device or vectors.device != device:
                    raise RuntimeError("Unexpected eigenpair device")
                pairs = values.cpu().numpy(), vectors.cpu().numpy()
                torch.cuda.synchronize(device)
            before_validation = perf_counter()
            if timed:
                row["download_seconds"] = before_validation - after_solver
            with mark("independent_cpu_validation"):
                row["validation"] = validate(matrix, *pairs, spectrum, k, evidence["acceptance_limits"])
            end = perf_counter()
            converged = count >= k
            valid = converged and row["validation"]["validation_status"] == "PASS"
            row.update(status="VALID" if valid else "INVALID", native_converged=converged,
                       native_termination="CONVERGED" if converged else "ITERATION_LIMIT"
                       if step == cfg["maximum_iterations"] else "UNKNOWN")
            if timed:
                row.update(
                    validation_seconds=end - before_validation,
                    end_to_end_wall_seconds=end - start,
                    time_to_valid_solution_seconds=end - start if valid else None,
                )
        except Exception as error:
            row.update(status="ERROR", error=f"{type(error).__name__}: {error}")
            if timed and start is not None:
                row["elapsed_before_error_seconds"] = perf_counter() - start
        finally:
            if memory_started:
                try:
                    row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                except RuntimeError as error:
                    row["memory_metrics_error"] = str(error)
            row.update(iterations=step, native_converged_count=count,
                       warnings=[{"category": w.category.__name__, "message": str(w.message)}
                                 for w in captured])
    return row, pairs


def summarize(rows):
    measured = [row for row in rows if row["phase"] == "measurement"]
    valid = [row for row in measured if row["status"] == "VALID"]
    result = {"attempts": len(measured), "statuses": dict(Counter(row["status"] for row in measured)),
              "valid_iterations": [row["iterations"] for row in valid]}
    for key in ("solver_wall_seconds", "time_to_valid_solution_seconds",
                "time_to_valid_solution_plus_shared_setup_seconds"):
        samples = [row[key] for row in valid]
        middle = statistics.median(samples) if samples else None
        result[key] = None if not samples else {
            "median": middle, "min": min(samples), "max": max(samples),
            "median_absolute_deviation": statistics.median(abs(x - middle) for x in samples),
        }
    return result


def run(mode, cfg, evidence, output, cpu_only_profile):
    import torch

    if str(torch.__version__) != cfg["torch_version"] or not torch.cuda.is_available():
        raise RuntimeError(f"Expected a visible CUDA device and PyTorch {cfg['torch_version']}")
    device = torch.device("cuda:0")
    output.mkdir(parents=True)
    metadata = {
        "mode": mode, "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg, "limits": evidence["acceptance_limits"],
        "git_head": command_output("git", "--git-dir=.git", "--work-tree=.", "rev-parse", "HEAD"),
        "source_sha256": {p.name: sha256(p) for p in
                          (CONFIG, Path(__file__), Path(__file__).with_name("trace.py"))},
        "environment": environment(torch, device),
        "numpy": np.__version__, "scipy": scipy.__version__,
    }
    write_json(output / "run.json", metadata)
    try:
        host_free = free_host_bytes()
        if host_free is not None and host_free < evidence["modeled_host_bytes"]:
            raise MemoryError("Insufficient free host RAM to load the archived fixture")
        start = perf_counter()
        matrix, initial, spectrum, digest = load_problem(evidence)
        if digest != cfg["input_sha256"]:
            raise ValueError("Archived fixture differs from the pinned input")
        n = np.prod(cfg["grid"])
        if (initial.shape != (n, cfg["block"]) or matrix.shape != (n, n)
                or initial.dtype != np.float64 or matrix.dtype != np.float64):
            raise ValueError("Unexpected archived input shape or precision")
        loaded = perf_counter()
        np.testing.assert_allclose(cpu_reference(cfg["grid"]), spectrum, rtol=0, atol=1e-12)
        metadata["shared_cpu_setup"] = {
            "archive_checksum_load_and_csr_reconstruction_seconds": loaded - start,
            "reference_recomputation_and_check_seconds": perf_counter() - loaded,
            "source_dir": evidence["source_dir"], "input_sha256": digest,
        }
        write_json(output / "run.json", metadata)
    except Exception as error:
        write_json(output / "summary.json", {"status": "SETUP_ERROR", "error": str(error)})
        return 2

    problem = matrix, initial, spectrum
    shared_setup_seconds = (
        metadata["shared_cpu_setup"]["archive_checksum_load_and_csr_reconstruction_seconds"]
        + metadata["shared_cpu_setup"]["reference_recomputation_and_check_seconds"]
    )
    rows = []
    profile_status = None
    with (output / "attempts.jsonl").open("w", encoding="utf-8") as log:
        def save(attempt_result):
            row, pairs = attempt_result
            if pairs is not None and row["phase"] != "warmup":
                try:
                    archive = output / f"{row['phase']}-{row['attempt']:02d}.npz"
                    np.savez_compressed(archive, eigenvalues=pairs[0], eigenvectors=pairs[1])
                    row["eigenpairs_sha256"] = sha256(archive)
                except Exception as error:
                    row.update(status="ERROR", archive_error=str(error), time_to_valid_solution_seconds=None)
            if row["phase"] == "measurement":
                valid_time = row["time_to_valid_solution_seconds"]
                row["time_to_valid_solution_plus_shared_setup_seconds"] = (
                    None if valid_time is None else valid_time + shared_setup_seconds
                )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)

        for index in range(1, cfg[mode]["warmups"] + 1):
            save(attempt(torch, device, cfg, evidence, problem, "warmup", index))
        if mode == "benchmark":
            for index in range(1, cfg[mode]["measurements"] + 1):
                save(attempt(torch, device, cfg, evidence, problem, "measurement", index))
        else:
            try:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if not cpu_only_profile:
                    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                        raise RuntimeError("CUDA activity unavailable; use --cpu-only-profile explicitly")
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=activities, record_shapes=True,
                                            profile_memory=True) as profiler:
                    captured = attempt(torch, device, cfg, evidence, problem, "capture", 1,
                                       torch.profiler.record_function)
                save(captured)
                profile_status = export_profile(profiler, output, not cpu_only_profile)
            except Exception as error:
                profile_status = "CAPTURE_ERROR"
                write_json(output / "profile_summary.json", {"status": profile_status, "error": str(error)})
    if mode == "benchmark":
        summary = summarize(rows)
        write_json(output / "summary.json", summary)
        print(summary["statuses"])
        return int(summary["statuses"] != {"VALID": cfg[mode]["measurements"]})
    capture = next((row for row in rows if row["phase"] == "capture"), None)
    write_json(output / "summary.json", {"profile_status": profile_status,
                                        "capture_status": capture["status"] if capture else None})
    if profile_status not in ("CUDA_CAPTURED", "CPU_ONLY") or capture is None:
        return 2
    return int(capture["status"] != "VALID")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("benchmark", "profile"), required=True)
    parser.add_argument("--plan", action="store_true", help="Verify diagnostic metadata without importing PyTorch")
    parser.add_argument("--cpu-only-profile", action="store_true", help="Collect CPU events for a CUDA solve")
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args(argv)
    cfg, evidence = configuration()
    if args.plan:
        print(json.dumps({"mode": args.mode, "config": cfg, "limits": evidence["acceptance_limits"],
                          "vram_preflight_bytes": evidence["vram_preflight_bytes"]}, indent=2))
        return 0
    if args.cpu_only_profile and args.mode != "profile":
        parser.error("--cpu-only-profile is valid only for profile mode")
    target = (ARTIFACT_ROOT / args.mode).resolve()
    if args.output is None or args.output.resolve() == target or not args.output.resolve().is_relative_to(target):
        parser.error(f"Supply a new run directory under {target}")
    return run(args.mode, cfg, evidence, args.output, args.cpu_only_profile)


if __name__ == "__main__":
    raise SystemExit(main())
