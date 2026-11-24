"""Sequential GPU campaign. Importing or planning never initializes CUDA."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from time import perf_counter
import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from gpu_baseline.common import read_json, sha256, write_json
from gpu_baseline.run import environment
from gpu_convergence.analysis import grid_subspace_metrics, neumann3
from gpu_convergence.run import load_problem, to_device
from gpu_performance.cases import make_problem, validate
from gpu_performance.run import BASELINE_CONFIG, free_host_bytes
from gpu_valid_baseline.run import configuration
from gpu_autotune.plan import array_digest, jobs, rank

CONFIG = Path(__file__).with_name("config.json")


def atomic(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


@contextmanager
def lock(path):
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def telemetry():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,temperature.gpu,power.draw,clocks.sm,memory.used,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        return {"unavailable": str(error)}


def fixture(job, root):
    spec = job["workload"]
    path = root / f"input-{spec['id']}.npz"
    if not path.exists():
        if spec.get("archived"):
            cfg, evidence = configuration()
            matrix, initial, spectrum, digest = load_problem(evidence)
            if digest != cfg["input_sha256"]:
                raise ValueError("Archived control input changed")
        else:
            matrix, initial, spectrum = make_problem(spec, job["matrix_seed"], 43)
        arrays = {"spectrum": spectrum, "initial": initial}
        if sparse.issparse(matrix):
            arrays.update(data=matrix.data, indices=matrix.indices, indptr=matrix.indptr)
        else:
            # Independently compute the reference span for the requested Gaussian modes.
            arrays.update(matrix=matrix, reference=eigh(matrix, subset_by_index=(0, spec["k"]-1))[1])
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, **arrays)
        path.with_suffix(".tmp").replace(path)
    digest = sha256(path)
    checksum = path.with_suffix(".json")
    if checksum.exists() and read_json(checksum)["sha256"] != digest:
        raise ValueError(f"Fixture changed: {path}")
    if not checksum.exists():
        atomic(checksum, {"sha256": digest})
    with np.load(path, allow_pickle=False) as data:
        matrix = data["matrix"] if "matrix" in data else sparse.csr_matrix(
            (data["data"], data["indices"], data["indptr"]), shape=(job["n"], job["n"]))
        reference = data["reference"] if "reference" in data else None
        initial = data["initial"] if spec.get("archived") and job["initial_seed"] == 43 else None
        spectrum = data["spectrum"]
    rng = np.random.default_rng(job["initial_seed"])
    if initial is None:
        # Prefix is identical across widths for paired comparisons.
        initial = rng.standard_normal((job["block"], job["n"])).T.copy()
    elif initial.shape[1] < job["block"]:
        initial = np.column_stack((initial, rng.standard_normal(
            (job["block"]-initial.shape[1], job["n"])).T))
    return matrix, initial, spectrum, reference, path, digest


def assess(job, matrix, spectrum, reference, values, vectors, limits):
    metrics = validate(matrix, values, vectors, spectrum, job["workload"]["k"], limits)
    spec = job["workload"]
    if spec["family"] == "grid":
        metrics["subspace"] = grid_subspace_metrics(spec["grid"], vectors)
    elif np.linalg.matrix_rank(vectors) == spec["k"]:
        basis, _ = np.linalg.qr(vectors)
        metrics["subspace"] = {"sin_largest_principal_angle": float(
            np.linalg.norm(basis-reference@(reference.T@basis), 2)),
            "interpretation": "diagnostic against computed reference; sensitive to small gaps"}
    return metrics


def solve(torch, device, row, root, limits, stopping):
    spec, candidate = row["workload"], row["candidate"]
    row.update(host_free_bytes=free_host_bytes(), gpu_free_bytes=torch.cuda.mem_get_info(device)[0],
               telemetry_before=telemetry())
    if row["gpu_free_bytes"] < row["vram_bytes"] or (
            row["host_free_bytes"] is not None and row["host_free_bytes"] < row["host_bytes"]):
        row.update(status="SKIPPED", reason="Memory preflight")
        return
    start = perf_counter()
    matrix, initial, spectrum, reference, path, digest = fixture(row, root)
    row.update(input_file=path.name, input_sha256=digest, initial_sha256=array_digest(initial),
               matrix_2_norm=float(spectrum[-1]),
               reference_gap_at_k=float(spectrum[spec["k"]]-spectrum[spec["k"]-1]),
               fixture_seconds=perf_counter()-start)
    tol = 5e-9
    if candidate["tol"] == "scaled":
        tol = min(tol, limits["maximum_absolute_residual"] /
                  (2 * float(spectrum[-1]) * math.sqrt(1+limits["orthogonality_error_frobenius"])))
    tol *= candidate.get("tolerance_factor", 1)
    row.update(native_tolerance=tol, precision="float64", largest=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    preconditioner = neumann3(matrix) if candidate.get("preconditioner") else None
    prepared = perf_counter()
    operator = to_device(torch, device, matrix)
    inverse = to_device(torch, device, preconditioner) if preconditioner is not None else None
    x = torch.as_tensor(initial, device=device)
    torch.cuda.synchronize(device)
    begin = perf_counter()

    next_stop_check = begin

    def track(worker):
        nonlocal next_stop_check
        row.update(iterations=worker.ivars["istep"],
                   native_converged_count=worker.ivars["converged_count"])
        now = perf_counter()
        if stopping():
            raise KeyboardInterrupt
        if now >= next_stop_check:
            next_stop_check = now + 0.25
            if (root / "STOP").exists():
                raise KeyboardInterrupt

    with torch.no_grad():
        values, vectors = torch.lobpcg(operator, k=spec["k"], X=x, largest=False, iK=inverse,
                                       method=candidate["method"], niter=candidate["cap"],
                                       tol=tol, tracker=track)
    torch.cuda.synchronize(device)
    end = perf_counter()
    values, vectors = values.cpu().numpy(), vectors.cpu().numpy()
    downloaded = perf_counter()
    row.update(preconditioner_setup_seconds=prepared-start, upload_seconds=begin-prepared,
               solver_wall_seconds=end-begin, download_seconds=downloaded-end,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    export = root / (row["attempt_id"] + ".npz")
    with export.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, eigenvalues=values, eigenvectors=vectors)
    export.with_suffix(".tmp").replace(export)
    row.update(eigenpairs_file=export.name, eigenpairs_sha256=sha256(export))
    validation_start = perf_counter()
    try:
        metrics = assess(row, matrix, spectrum, reference, values, vectors, limits)
    except ValueError as error:
        row["validation_error"] = str(error)
        raise
    validation_seconds = perf_counter()-validation_start
    row["validation_seconds"] = validation_seconds
    row.update(metrics)
    native = row["native_converged_count"] >= spec["k"]
    valid = native and metrics["validation_status"] == "PASS"
    row.update(native_converged=native, native_termination="CONVERGED" if native else
               "ITERATION_LIMIT" if row["iterations"] == candidate["cap"] else "UNKNOWN",
               status="VALID" if valid else "INVALID",
               reason=None if valid else "Independent validation failed" if
               metrics["validation_status"] != "PASS" else "Native convergence not reached")
    row["end_to_end_wall_seconds"] = row["fixture_seconds"] + downloaded-start + validation_seconds
    row["time_to_valid_solution_seconds"] = row["end_to_end_wall_seconds"] if valid else None


def records(root):
    return [read_json(path) for path in sorted(root.glob("attempt-*.json"))]


def execute(config, root, stage_limit, resume):
    from gpu_autotune.dataset import export_dataset
    import torch

    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    if not root.is_dir():
        raise ValueError("Resume requires an existing campaign directory")
    with lock(root / ".lock"):
        if (root / "STOP").exists():
            raise ValueError("Remove the STOP file before resuming")
        if str(torch.__version__) != config["torch"] or not torch.cuda.is_available():
            raise RuntimeError("Pinned CUDA PyTorch build required")
        device = torch.device("cuda:0")
        info = environment(torch, device)
        if info["gpu_name"] != "NVIDIA GeForce RTX 3060 Ti":
            raise RuntimeError("Campaign is configured for RTX 3060 Ti")
        limits = read_json(BASELINE_CONFIG)["independent_validation"]
        source = {str(p): sha256(p) for folder in ("gpu_autotune", "gpu_convergence",
                  "gpu_performance", "gpu_valid_baseline", "gpu_baseline", "validation")
                  for p in Path(folder).glob("*") if p.suffix in (".py", ".json")}
        git = ["git", "--git-dir=.git", "--work-tree=."]
        identity = {"config": config, "limits": limits, "source": source,
                    "git": subprocess.check_output(git+["rev-parse","HEAD"], text=True).strip(),
                    "gpu_uuid": info["gpu_uuid"], "packages": info["packages"],
                    "torch_git": info["torch_git_version"],
                    "driver": info["nvidia_smi_devices"]["stdout"]}
        run = root / "run.json"
        if run.exists():
            if read_json(run)["identity"] != identity:
                raise ValueError("Campaign identity changed")
        else:
            atomic(run, {"identity": identity, "environment": info})
        interrupted = False

        def stop(_signal, _frame):
            nonlocal interrupted
            interrupted = True

        old = signal.signal(signal.SIGINT, stop)
        try:
            existing = records(root)
            for row in existing:
                if row["status"] == "RUNNING":
                    row.update(status="INTERRUPTED", reason="Process ended before checkpoint")
                    atomic(root / (row["attempt_id"]+".json"), row)
            selected = None
            for stage in ("screen", "confirm", "holdout"):
                if interrupted or (root/"STOP").exists():
                    return
                rows = records(root)
                if stage != "screen":
                    previous = "screen" if stage == "confirm" else "confirm"
                    prior = [r for r in rows if r["stage"] == previous and r["phase"] == "measurement"
                             and r["status"] != "INTERRUPTED"]
                    ranks = {family: rank(prior, family) for family in ("grid","gaussian")}
                    count = config["stages"]["confirm"]["promote"] if stage == "confirm" else 1
                    anchors = set(config.get("anchors", ["control"]))
                    selected = {family: sorted(anchors | set([s["candidate"] for s in scores
                                 if s["valid"] and (stage == "holdout" or "anchors" not in config or s["candidate"] not in anchors)][:count]))
                                for family, scores in ranks.items()}
                    decision = {"ranking": ranks, "selected": selected,
                                "winner": {family: next((s["candidate"] for s in scores if s["valid"]), None)
                                           for family, scores in ranks.items()}}
                    selection_path = root / f"selection-{stage}.json"
                    if selection_path.exists() and read_json(selection_path) != decision:
                        raise ValueError("Previously frozen selection changed")
                    atomic(selection_path, decision)
                done = {r["id"] for r in rows if r["status"] != "INTERRUPTED"}
                counts = {}
                for row in rows:
                    counts[row["id"]] = counts.get(row["id"], 0) + 1
                for job in schedule(config, stage, selected):
                    if interrupted or (root/"STOP").exists():
                        return
                    if job["id"] in done:
                        continue
                    aid = f"attempt-{job['id']}-{counts.get(job['id'],0)+1}"
                    row = dict(job, attempt_id=aid, status="RUNNING", git_commit=identity["git"],
                               started_utc=datetime.now(timezone.utc).isoformat(),
                               time_to_valid_solution_seconds=None)
                    checkpoint = root / (aid+".json")
                    atomic(checkpoint, row)
                    print(aid, flush=True)
                    with warnings.catch_warnings(record=True) as captured:
                        warnings.simplefilter("always")
                        try:
                            solve(torch, device, row, root, limits, lambda: interrupted)
                        except KeyboardInterrupt:
                            row.update(status="INTERRUPTED", reason="Stop requested")
                        except Exception as error:
                            row.update(status="ERROR", reason=f"{type(error).__name__}: {error}")
                    row["warnings"] = [str(w.message) for w in captured]
                    row["telemetry_after"] = telemetry()
                    row["finished_utc"] = datetime.now(timezone.utc).isoformat()
                    atomic(checkpoint, row)
                    print(row["status"], flush=True)
                if stage == stage_limit:
                    break
        finally:
            signal.signal(signal.SIGINT, old)
            export_dataset(root)


def schedule(config, stage, selected):
    warmed = set()
    for job in jobs(config, stage, selected):
        key = job["workload"]["id"], job["candidate"]["id"]
        if key not in warmed:
            warmed.add(key)
            yield dict(job, id=job["id"]+"-warmup", phase="warmup")
        yield dict(job, phase="measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--through", choices=["screen","confirm","holdout"], default="holdout")
    parser.add_argument("--config", choices=["original", "expanded"], default="original")
    args = parser.parse_args()
    config = read_json(CONFIG if args.config == "original" else CONFIG.with_name("expanded.json"))
    if args.plan:
        stages = {stage: list(schedule(config, stage, None)) for stage in config["stages"]}
        from collections import Counter
        counts = {stage: dict(Counter(job["phase"] for job in stage_jobs))
                  for stage, stage_jobs in stages.items()}
        maxima = {}
        for stage, stage_jobs in stages.items():
            limit = len(config["candidates"]) if stage == "screen" else (
                config["stages"]["confirm"]["promote"] + len(config.get("anchors", ["control"]))
                if stage == "confirm" else 1 + len(config.get("anchors", ["control"])))
            groups = {}
            for job in stage_jobs:
                groups.setdefault((job["workload"]["id"], job["phase"]), set()).add(job["candidate"]["id"])
            maxima[stage] = {phase: sum(min(limit, len(ids)) for (wid, kind), ids in groups.items()
                if kind == phase) * (config["stages"][stage]["repeats"] *
                len(config["stages"][stage]["seeds"]) if phase == "measurement" else 1)
                for phase in ("measurement", "warmup")}
        print(json.dumps({"conditional_expansion_superset": stages, "superset_counts": counts,
                          "selection_upper_bounds": maxima,
                          "config": config}, indent=2))
    elif args.output:
        execute(config, args.output, args.through, args.resume)
    else:
        parser.error("Provide a new output directory or --plan")


if __name__ == "__main__":
    main()





