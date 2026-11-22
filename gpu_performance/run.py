"""Time the unmodified CUDA LOBPCG solver on a bounded workload."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import sys
from time import perf_counter
import warnings

import numpy as np
import scipy
from scipy.sparse import issparse

from gpu_baseline.common import read_json, sha256, write_json
from gpu_baseline.run import command_output, environment
from gpu_performance.cases import dimensions, estimate_bytes, make_problem, validate


CONFIG = Path(__file__).with_name("pilot.json")
PROFILES = {name: CONFIG.with_name(name + ".json") for name in ("pilot", "gaussian", "laplacian")}
BASELINE_CONFIG = CONFIG.parents[1] / "gpu_baseline" / "benchmark.json"
MIB = 2**20


def load_profile(name):
    cfg = read_json(CONFIG)
    if name != "pilot":
        cfg["cases"] = read_json(PROFILES[name])["cases"]
    if name == "gaussian":
        cfg.pop("spectral_norm_bound")  # The raw kernel has a case-specific norm.
    return cfg


def estimate_cases(profile, selected, limits, reserve_mib):
    estimates = {}
    required_family = {"gaussian": "gaussian", "laplacian": "grid"}.get(profile)
    for spec in selected:
        case_id, family = spec["id"], spec["family"]
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]*", case_id) or case_id in estimates
                or (required_family is not None and family != required_family)
                or (profile == "pilot" and family not in ("grid", "rotated"))):
            raise ValueError(f"Invalid or duplicate case ID/family: {case_id}")
        n, nnz = dimensions(spec)
        k, block = spec["k"], spec.get("block", spec["k"])
        if family == "grid" and any(type(side) is not int or side < 2 for side in spec["grid"]):
            raise ValueError(f"Invalid grid sides: {case_id}")
        if family == "gaussian" and (type(spec["features"]) is not int or not 1 <= spec["features"] <= 32):
            raise ValueError(f"Invalid feature count: {case_id}")
        max_n, max_block = {
            "pilot": (1280 if family == "grid" else 512, 8),
            "gaussian": (4096, 32),
            "laplacian": (16384, 16),
        }[profile]
        if (any(type(value) is not int for value in (n, k, block))
                or not 0 < k <= block <= max_block or not 3 * block <= n <= max_n):
            raise ValueError(f"Case exceeds the staged dimension/block limits: {case_id}")
        layout = "coo" if family == "grid" else "dense"
        estimate = estimate_bytes(n, nnz, block, layout)
        # The raw Gaussian matrix has entries in [0, 1], hence a row-sum bound of n.
        norm_bound = n if family == "gaussian" else 8
        host_copies = 6 if family == "rotated" else 4
        estimates[case_id] = {
            "n": n, "nnz": nnz, "k": k, "block": block, "layout": layout, **estimate,
            "vram_preflight_bytes": estimate["modeled_total_bytes"] + reserve_mib * MIB,
            "modeled_host_bytes": host_copies * estimate["matrix_bytes"] + estimate["modeled_workspace_bytes"],
            "spectral_norm_bound": norm_bound,
            "native_tolerance_upper_bound": native_bound(norm_bound, limits),
        }
    return estimates


def native_bound(norm, limits):
    return limits["maximum_absolute_residual"] / (
        2 * norm * math.sqrt(1 + limits["orthogonality_error_frobenius"])
    )


def free_host_bytes():
    if sys.platform != "win32":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total_physical", ctypes.c_uint64), ("available_physical", ctypes.c_uint64),
                    ("other_fields", ctypes.c_uint64 * 5)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.available_physical


def attempt(torch, device, spec, cfg, limits, problem, estimate, phase, index, destination):
    matrix, initial, spectrum = problem
    record = {"case": spec["id"], "phase": phase, "attempt": index,
              "time_to_valid_solution_seconds": None}
    last = {}
    k = spec["k"]

    def track(worker):
        last.update(iterations=worker.ivars["istep"],
                    native_converged_count=worker.ivars["converged_count"])

    start = perf_counter()
    measure_memory = False
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            free, _ = torch.cuda.mem_get_info(device)
            record["device_free_before_bytes"] = free
            if estimate["vram_preflight_bytes"] > free:
                record.update(status="SKIP", reason="VRAM preflight")
                return record
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            measure_memory = True
            start = perf_counter()
            if issparse(matrix):
                coo = matrix.tocoo()
                operator = torch.sparse_coo_tensor(
                    np.stack((coo.row, coo.col)), coo.data, size=coo.shape, device=device,
                ).coalesce()
            else:
                operator = torch.as_tensor(matrix, device=device)
            x = torch.as_tensor(initial, device=device)
            torch.cuda.synchronize(device)
            solve_start = perf_counter()
            record["input_wall_seconds"] = solve_start - start
            with torch.no_grad():
                values, vectors = torch.lobpcg(
                    operator, k=k, X=x, largest=False, method=cfg["method"],
                    tol=cfg["native_tolerance"], niter=cfg["maximum_iterations"], tracker=track,
                )
            torch.cuda.synchronize(device)
            solve_end = perf_counter()
            record["solver_wall_seconds"] = solve_end - solve_start
            if values.device != device or vectors.device != device:
                raise RuntimeError("Unexpected eigenpair device")
            values, vectors = values.cpu().numpy(), vectors.cpu().numpy()
            copy_end = perf_counter()
            record["output_wall_seconds"] = copy_end - solve_end
            record.update(validate(matrix, values, vectors, spectrum, k, limits))
            end = perf_counter()
            record.update(last, validation_wall_seconds=end - copy_end,
                          end_to_end_wall_seconds=end - start)
            native = last["native_converged_count"] >= k
            record["native_converged"] = native
            record["native_termination"] = (
                "CONVERGED" if native else "ITERATION_LIMIT" if
                last["iterations"] == cfg["maximum_iterations"] else "UNKNOWN"
            )
            record["status"] = "VALID" if native and record["validation_status"] == "PASS" else "INVALID"
            if record["status"] == "VALID":
                record["time_to_valid_solution_seconds"] = end - start
            if phase == "measurement":
                path = destination / f"{spec['id']}-{index}.npz"
                np.savez_compressed(path, eigenvalues=values, eigenvectors=vectors)
                record["eigenpairs_sha256"] = sha256(path)
        except Exception as error:
            record.update(last, status="ERROR", error=f"{type(error).__name__}: {error}",
                          time_to_valid_solution_seconds=None,
                          elapsed_before_error_seconds=perf_counter() - start)
        finally:
            if measure_memory:
                try:
                    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                except RuntimeError as error:
                    record["memory_metrics_error"] = str(error)
            record["warnings"] = [{"category": w.category.__name__, "message": str(w.message)}
                                  for w in captured]
    return record


def summarize(case, records):
    measurements = [r for r in records if r["phase"] == "measurement"]
    result = {"case": case, "attempts": len(measurements),
              "statuses": dict(Counter(r["status"] for r in measurements))}
    valid = [r for r in measurements if r["status"] == "VALID"]
    for key in ("time_to_valid_solution_seconds", "solver_wall_seconds"):
        samples = [r[key] for r in valid]
        result[key] = {"median": statistics.median(samples), "min": min(samples),
                       "max": max(samples)} if samples else None
    return result


def run(profile, cfg, selected, estimates, limits, output):
    import torch

    if str(torch.__version__) != cfg["torch_version"] or not torch.cuda.is_available():
        raise RuntimeError(f"Required a visible CUDA device and PyTorch {cfg['torch_version']}")
    device = torch.device(cfg["device"])
    output.mkdir(parents=True)
    write_json(output / "run.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "head": command_output("git", "--git-dir=.git", "--work-tree=.", "rev-parse", "HEAD"),
        "source_sha256": {path.name: sha256(path) for path in
                          {CONFIG, PROFILES[profile], BASELINE_CONFIG, Path(__file__),
                           Path(__file__).with_name("cases.py")}},
        "profile": profile,
        "config": cfg, "selected": [s["id"] for s in selected], "acceptance_limits": limits,
        "estimates": estimates,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "environment": environment(torch, device),
    })
    summaries = []
    archives = {}
    with (output / "attempts.jsonl").open("w", encoding="utf-8") as trace:
        for spec in selected:
            case = spec["id"]
            estimate = estimates[case]
            free_device, _ = torch.cuda.mem_get_info(device)
            free_host = free_host_bytes()
            setup_issue = {}
            reference_info = {}
            if estimate["vram_preflight_bytes"] > free_device:
                setup_issue = {"status": "SKIP", "reason": "VRAM before fixture preparation"}
            elif free_host is not None and estimate["modeled_host_bytes"] > free_host:
                setup_issue = {"status": "SKIP", "reason": "Host memory before fixture preparation"}
            else:
                try:
                    problem = make_problem(spec, cfg["matrix_seed"], cfg["initialization_seed"])
                    matrix, initial, spectrum = problem
                    norm = max(abs(spectrum[0]), abs(spectrum[-1]))
                    bound = native_bound(norm, limits)
                    reference_info = {
                        "reference_matrix_2_norm": float(norm),
                        "native_tolerance_bound_from_reference": float(bound),
                        "native_tolerance_within_reference_bound": bool(cfg["native_tolerance"] <= bound),
                    }
                    if not reference_info["native_tolerance_within_reference_bound"]:
                        print(f"{case}: fixed native tolerance exceeds the sufficient bound for the absolute gate; "
                              "independent checks still apply", flush=True)
                    payload = {"initial": initial, "reference_spectrum": spectrum}
                    if issparse(matrix):
                        payload.update(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                                       shape=matrix.shape)
                    else:
                        payload["matrix"] = matrix
                    path = output / f"{case}-input.npz"
                    np.savez_compressed(path, **payload)
                    archives[path.name] = sha256(path)
                except Exception as error:
                    setup_issue = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}
            records = []
            for phase, count in (("warmup", cfg["warmups"]), ("measurement", cfg["repetitions"])):
                for index in range(1, count + 1):
                    if setup_issue:
                        row = {"case": case, "phase": phase, "attempt": index, **setup_issue,
                               "device_free_before_bytes": free_device, "host_free_before_bytes": free_host,
                               "warnings": [], "time_to_valid_solution_seconds": None}
                    else:
                        row = attempt(torch, device, spec, cfg, limits, problem, estimate,
                                      phase, index, output)
                    row.update(reference_info)
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                    trace.flush()
                    records.append(row)
            summary = summarize(case, records)
            summaries.append(summary)
            print(case, summary["statuses"], flush=True)
    write_json(output / "summary.json", {"measurements": summaries, "input_archives": archives})
    write_json(output / "device_after.json", command_output("nvidia-smi"))
    return int(any(s["statuses"] != {"VALID": cfg["repetitions"]} for s in summaries))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--config", choices=tuple(PROFILES), default="pilot")
    parser.add_argument("--estimate", "--dry-run", action="store_true",
                        help="List selected cases and memory estimates without using CUDA")
    parser.add_argument("--available-vram-mib", type=int, help="Compare dry-run estimates to a supplied snapshot")
    parser.add_argument("--case", help="Select one case from the configuration")
    args = parser.parse_args(argv)
    if args.available_vram_mib is not None and (not args.estimate or args.available_vram_mib <= 0):
        parser.error("--available-vram-mib requires --estimate and a positive snapshot")
    if not args.estimate and args.config != "pilot" and args.case is None:
        parser.error("Select one larger workload with --case")
    cfg = load_profile(args.config)
    selected = [s for s in cfg["cases"] if args.case is None or s["id"] == args.case]
    if not selected:
        parser.error("Unknown case for this configuration")
    limits = read_json(BASELINE_CONFIG)["independent_validation"]
    try:
        estimates = estimate_cases(args.config, selected, limits, cfg["vram_reserve_mib"])
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    tolerance = cfg["native_tolerance"]
    if (not math.isfinite(tolerance) or tolerance <= 0
            or (args.config != "gaussian" and tolerance > native_bound(cfg["spectral_norm_bound"], limits))):
        parser.error("Native tolerance violates the selected configuration's accuracy policy")
    if args.estimate:
        if args.available_vram_mib is not None:
            for estimate in estimates.values():
                estimate["fits_supplied_snapshot"] = (
                    estimate["vram_preflight_bytes"] <= args.available_vram_mib * MIB
                )
        print(json.dumps({"profile": args.config, "settings": {key: cfg[key] for key in
                          ("precision", "method", "native_tolerance", "maximum_iterations", "warmups",
                           "repetitions", "vram_reserve_mib")},
                          "available_vram_snapshot_mib": args.available_vram_mib,
                          "cases": estimates}, indent=2))
        return 0
    if args.output is None:
        parser.error("Supply a new output directory or use --estimate")
    return run(args.config, cfg, selected, estimates, limits, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
