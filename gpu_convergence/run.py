"""Replay one archived input with an explicitly labeled, untimed CUDA trace."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy import sparse

from gpu_baseline.common import read_json, sha256, write_json
from gpu_baseline.run import command_output, environment
from gpu_convergence.analysis import grid_subspace_metrics, neumann3
from gpu_performance.cases import estimate_bytes, validate
from gpu_performance.run import BASELINE_CONFIG, MIB, free_host_bytes


PLAN = Path(__file__).with_name("experiments.json")


class Tracker:
    """Capture device data on the same stream and fetch all samples after solve."""

    def __init__(self, torch, device, block, budget, stride, tolerance, requested):
        self.stride = stride
        self.tolerance = tolerance
        self.requested = requested
        self.buffer = torch.empty((budget // stride + 2, 3, block), device=device, dtype=torch.float64)
        self.samples = []
        self.step = 0
        self.count = 0
        self.norm_estimates = {}

    def __call__(self, worker):
        self.step = worker.ivars["istep"]
        self.count = worker.ivars["converged_count"]
        if self.step == 1:
            self.norm_estimates = {key: worker.fvars[key] for key in ("A_norm", "B_norm")}
        terminal = worker.ivars["iterations_left"] == 0 or self.count >= self.requested
        if self.step != 1 and self.step % self.stride and not terminal:
            return
        target = self.buffer[len(self.samples)]
        target[0].copy_(worker.E)
        target[1].copy_(worker.R.norm(dim=0))
        target[2].copy_(worker.tvars["rerr"])
        self.samples.append((self.step, self.count))

    def history(self):
        host = self.buffer[:len(self.samples)].cpu().numpy()
        result = []
        for (step, count), (values, residuals, quotient) in zip(self.samples, host):
            result.append({
                "iteration": step, "native_converged_prefix": count,
                "ritz_values": finite_list(values), "absolute_residuals": finite_list(residuals),
                "native_quotients": finite_list(quotient),
                "below_native_tolerance": (quotient < self.tolerance).tolist(),
                "in_converged_prefix": (np.arange(quotient.size) < count).tolist(),
            })
        return result


def finite_list(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def describe(name):
    plan = read_json(PLAN)
    entry = plan["experiments"][name]
    folder = Path(plan["archives"][entry["archive"]])
    meta = read_json(folder / "run.json")
    case, = meta["selected"]
    cfg = meta["config"]
    spec = next(spec for spec in cfg["cases"] if spec["id"] == case)
    limits = read_json(BASELINE_CONFIG)["independent_validation"]
    if meta["acceptance_limits"] != limits:
        raise ValueError("Archived independent limits differ from the baseline policy")
    source_block = spec.get("block", spec["k"])
    k = entry.get("requested", spec["k"])
    estimate = meta["estimates"][case]
    block = max(k, source_block)
    size = estimate_bytes(estimate["n"], estimate["nnz"], block, estimate["layout"])
    iterations = entry.get("iterations", cfg["maximum_iterations"])
    stride = plan["sample_stride"]
    trace_bytes = (iterations // stride + 2) * 3 * block * 8
    # A radius-three five-point stencil has at most 25 entries per row.
    preconditioner_bytes = 3 * 25 * estimate["n"] * 24 if entry.get("preconditioner") else 0
    return {
        "experiment": name, "change": entry["change"], "source_dir": str(folder), "case": case,
        "original_requested": spec["k"], "source_block": source_block, "requested": k, "block": block,
        "added_column_seed": [cfg["initialization_seed"], k] if block > source_block else None,
        "method": entry.get("method", cfg["method"]), "preconditioner": entry.get("preconditioner"),
        "maximum_iterations": iterations, "native_tolerance": cfg["native_tolerance"],
        "torch_version": cfg["torch_version"], "sampling_stride": stride, "grid": spec.get("grid"),
        "acceptance_limits": limits, "diagnostic_only": True,
        "vram_preflight_bytes": size["modeled_total_bytes"] + cfg["vram_reserve_mib"] * MIB
        + trace_bytes + preconditioner_bytes,
        "modeled_host_bytes": estimate["modeled_host_bytes"] + preconditioner_bytes,
    }


def load_problem(description):
    folder = Path(description["source_dir"])
    file = folder / f"{description['case']}-input.npz"
    digest = sha256(file)
    if read_json(folder / "summary.json")["input_archives"][file.name] != digest:
        raise ValueError("Archived input hash mismatch")
    with np.load(file, allow_pickle=False) as archived:
        matrix = (archived["matrix"] if "matrix" in archived else sparse.csr_matrix(
            (archived["data"], archived["indices"], archived["indptr"]),
            shape=tuple(archived["shape"]),
        ))
        initial, spectrum = archived["initial"], archived["reference_spectrum"]
    added = description["block"] - description["source_block"]
    if added:
        rng = np.random.default_rng(description["added_column_seed"])
        initial = np.column_stack((initial, rng.standard_normal((matrix.shape[0], added))))
    return matrix, initial, spectrum, digest


def to_device(torch, device, matrix):
    if sparse.issparse(matrix):
        coo = matrix.tocoo()
        return torch.sparse_coo_tensor(
            np.stack((coo.row, coo.col)), coo.data, size=coo.shape, device=device,
        ).coalesce()
    return torch.as_tensor(matrix, device=device)


def run(description, destination):
    import torch

    if str(torch.__version__) != description["torch_version"] or not torch.cuda.is_available():
        raise RuntimeError("The archived PyTorch CUDA version and a visible CUDA device are required")
    device = torch.device("cuda:0")
    destination.mkdir(parents=True)
    record = {**description, "git_head": command_output(
        "git", "--git-dir=.git", "--work-tree=.", "rev-parse", "HEAD"),
              "environment": environment(torch, device), "status": "ERROR"}
    record["source_sha256"] = {path.name: sha256(path) for path in
                              (PLAN, Path(__file__), Path(__file__).with_name("analysis.py"))}
    tracker = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            free, _ = torch.cuda.mem_get_info(device)
            host = free_host_bytes()
            record.update(device_free_before_bytes=free, host_free_before_bytes=host)
            if free < description["vram_preflight_bytes"] or (
                host is not None and host < description["modeled_host_bytes"]
            ):
                record.update(status="SKIP", reason="Insufficient free memory in diagnostic preflight")
            else:
                matrix, initial, spectrum, digest = load_problem(description)
                record["input_sha256"] = digest
                k = description["requested"]
                tracker = Tracker(torch, device, description["block"], description["maximum_iterations"],
                                  description["sampling_stride"], description["native_tolerance"], k)
                operator = to_device(torch, device, matrix)
                x = torch.as_tensor(initial, device=device)
                solver_inputs = {}
                if description["preconditioner"] == "neumann3":
                    solver_inputs["iK"] = to_device(torch, device, neumann3(matrix))
                with torch.no_grad():
                    values, vectors = torch.lobpcg(
                        operator, X=x, k=k, largest=False, method=description["method"],
                        niter=description["maximum_iterations"], tol=description["native_tolerance"],
                        tracker=tracker, **solver_inputs,
                    )
                if values.device != device or vectors.device != device:
                    raise RuntimeError("Unexpected eigenpair device")
                values, vectors = values.cpu().numpy(), vectors.cpu().numpy()
                path = destination / "eigenpairs.npz"
                np.savez_compressed(path, eigenvalues=values, eigenvectors=vectors)
                record["eigenpairs_sha256"] = sha256(path)
                record["independent_validation"] = validate(
                    matrix, values, vectors, spectrum, k, description["acceptance_limits"],
                )
                if description["grid"] is not None:
                    record["grid_subspace"] = grid_subspace_metrics(description["grid"], vectors)
                record["status"] = "RETURNED"
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        if tracker is not None:
            record["last_completed_iteration"] = tracker.step
            record["native_converged_prefix"] = tracker.count
            record["native_norm_estimates"] = tracker.norm_estimates
            if record["status"] == "RETURNED":
                record["native_converged"] = tracker.count >= description["requested"]
                record["native_termination"] = (
                    "CONVERGED" if record["native_converged"] else "ITERATION_LIMIT"
                    if tracker.step == description["maximum_iterations"] else "UNKNOWN"
                )
            try:
                write_json(destination / "history.json", tracker.history())
            except Exception as error:
                record["history_error"] = f"{type(error).__name__}: {error}"
    record["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in captured]
    write_json(destination / "result.json", record)
    print(description["experiment"], record["status"], record.get("native_termination", ""))
    if record["status"] != "RETURNED" or "history_error" in record:
        return 2
    return int(not record["native_converged"] or record["independent_validation"]["validation_status"] != "PASS")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=read_json(PLAN)["experiments"], required=True)
    parser.add_argument("--estimate", action="store_true", help="Read archived metadata only")
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args(argv)
    description = describe(args.experiment)
    if args.estimate:
        print(json.dumps(description, indent=2))
        return 0
    if args.output is None:
        parser.error("Provide a fresh output directory")
    for root in ("artifacts/gpu-manual", "performance_runs", "results"):
        if args.output.resolve().is_relative_to(Path(root).resolve()):
            parser.error("Use a separate output directory for convergence diagnostics")
    return run(description, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
