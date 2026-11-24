"""Plan and rank fixed upstream LOBPCG experiments."""
import hashlib
import math
import statistics

from gpu_performance.cases import dimensions, estimate_bytes

MIB = 1024**2


def jobs(config, stage, selected=None):
    settings = config["stages"][stage]
    for workload in config["workloads"]:
        if stage == "screen" and workload["role"] != "screen":
            continue
        if stage == "confirm" and workload["role"] == "holdout":
            continue
        if stage == "holdout" and workload["role"] != "holdout":
            continue
        n, nnz = dimensions(workload)
        family = workload["family"]
        for seed in settings["seeds"]:
            for repeat in range(1, settings["repeats"] + 1):
                candidates = config["candidates"]
                # Alternate order to reduce systematic order effects.
                if (seed + repeat) % 2:
                    candidates = reversed(candidates)
                for candidate in candidates:
                    cid = candidate["id"]
                    if selected is not None and cid not in selected[family]:
                        continue
                    if candidate.get("grid_only") and family != "grid":
                        continue
                    k = workload["k"]
                    block = k if candidate["width"] == "k" else math.ceil(candidate.get("width_ratio", 1.6)*k)
                    modeled = estimate_bytes(n, nnz, block, "coo" if family == "grid" else "dense")
                    precond = 24 * 25 * n if candidate.get("preconditioner") else 0
                    yield {
                        "id": f"{stage}-{workload['id']}-{seed}-{repeat}-{cid}",
                        "stage": stage, "workload": workload, "candidate": candidate,
                        "matrix_seed": None if family == "grid" else config["matrix_seed"],
                        "initial_seed": seed, "repeat": repeat, "n": n, "nnz": nnz,
                        "block": block,
                        "vram_bytes": modeled["modeled_total_bytes"] + precond + config["reserve_mib"]*MIB,
                        "host_bytes": (64*n*n if family == "gaussian" else 128*nnz)
                        + 64*n*block + 2*precond + 128*MIB,
                    }


def rank(rows, family):
    scores = []
    for cid in sorted({r["candidate"]["id"] for r in rows if r["workload"]["family"] == family}):
        group = [r for r in rows if r["candidate"]["id"] == cid and r["workload"]["family"] == family]
        valid = [r["time_to_valid_solution_seconds"] for r in group if r["status"] == "VALID"]
        scores.append({"candidate": cid, "valid": len(valid), "attempts": len(group),
                       "median_seconds": statistics.median(valid) if valid else None})
    return sorted(scores, key=lambda s: (-s["valid"], s["median_seconds"]
                  if s["median_seconds"] is not None else math.inf, s["candidate"]))


def array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()

