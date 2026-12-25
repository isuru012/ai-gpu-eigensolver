import math
from pathlib import Path
import numpy as np
from gpu_application.fixtures import validate
from phase3_transfer.fixtures import LIMITS
from amd_rocm.common import ROOT, digest, read, require
from amd_rocm.fixtures import FORMATS, matrix


def rows(batch, job, elapsed=None):

    require(digest(ROOT / "gpu_application/fixtures.py") ==
            read(ROOT / "amd_rocm/nvidia_payloads.json")["validator"], "Registered validator changed")
    folder = Path(job["fixture"]) / job["case"]
    a = matrix(folder, job["case"])
    with np.load(folder / "reference.npz", allow_pickle=False) as data:
        ref, basis = data["values"], data["vectors"]
    norm = read(folder / "meta.json")["norm"]
    out = []
    for i in range(4):
        name = batch / f"call-{i}.json"
        row = read(name) if name.exists() else dict(call=i, warmup=i==0, status="NOT_RUN")
        require(row["call"] == i and row["warmup"] == (i==0), "Call identity")
        if row["status"] == "RETURNED":
            require(0 < row["solver_seconds"] <= row["total_seconds"] and 0 < row["iterations"] <= 900,
                    "Invalid timing or iteration receipt")
            if elapsed is None:
                from time import perf_counter
                start = perf_counter()
            with np.load(batch / f"call-{i}.npz", allow_pickle=False) as eigen:
                try:
                    report = validate(a, eigen["values"], eigen["vectors"], ref, basis,
                                      norm, LIMITS, FORMATS[job["case"]][1])
                except ValueError as error:
                    report = dict(validation_status="FAIL", failures=["malformed"], error=str(error))
            if elapsed is None:
                seconds = perf_counter()-start
            else:
                seconds = elapsed[i].get("validation_seconds")
            native = row["native_count"]>=8
            rank = report.get("subspace_sine") is not None and math.isfinite(report["subspace_sine"])
            good = report["validation_status"]=="PASS" and rank
            row.update(native_converged=native, validation=clean(report), numerically_valid=good,
                       outcome="VALID" if native and good else "NONCONVERGED" if not native else "INVALID",
                       validation_seconds=seconds,
                       valid_seconds=row["total_seconds"]+seconds if native and good else None)
        else:
            row.update(outcome=row["status"], valid_seconds=None)
        out.append(row)
    return out


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return None if isinstance(x,float) and not math.isfinite(x) else x
