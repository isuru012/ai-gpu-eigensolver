"""One sequential batch per subprocess; host validation runs after timing."""
import importlib.util
import platform
import sys
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import torch
from amd_rocm.common import QUALIFICATION_INTERRUPTED, digest, preflight, read, require, resources, save
from amd_rocm.fixtures import FORMATS, matrix


def environment():
    require(torch.__version__.split("+")[0] == "2.11.0" and
            str(torch.version.hip).startswith("7.2") and torch.version.cuda is None,
            "Require pinned ROCm PyTorch 2.11.0 / HIP 7.2")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expose exactly one HIP device")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    require("MI300X" in props.name and props.gcnArchName.split(":")[0] == "gfx942", "MI300X/gfx942 required")
    require(props.total_memory >= 175*1024**3, "Full, unpartitioned MI300X required")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    require(torch.backends.cuda.matmul.fp32_precision=="ieee", "FP32 precision setting unavailable")
    return device, dict(torch=torch.__version__, revision=torch.version.git_version, hip=torch.version.hip,
                        python=sys.version, platform=platform.platform(), gpu=props.name,
                        arch=props.gcnArchName, device=str(device), memory=props.total_memory,
                        precision=torch.backends.cuda.matmul.fp32_precision,
                        threads=torch.get_num_threads())


def compatible():
    device, env = environment()
    for dtype in (torch.float32, torch.float64):
        a = torch.eye(6, device=device, dtype=dtype)
        x = torch.ones((6, 2), device=device, dtype=dtype)
        for operator in (a, a.to_sparse_coo()):
            torch.testing.assert_close(operator @ x, x, rtol=0, atol=0)
        if dtype == torch.float64:
            torch.testing.assert_close(torch.linalg.eigvalsh(a), x[:, 0], rtol=0, atol=0)
            torch.linalg.qr(x)
    torch.cuda.synchronize(device)
    return env


def execute(batch):
    from traceback import format_exc

    job = read(batch / "reservation.json")
    source = batch / "solver.py"
    require(digest(source) == job["solver_sha256"], "Solver identity")
    spec = importlib.util.spec_from_file_location("amd_pinned_lobpcg", source)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    device, env = environment()
    save(batch / "environment.json", env)
    fixture = Path(job["fixture"]) / job["case"]
    n, largest, is_sparse = FORMATS[job["case"]]
    meta = read(fixture / "meta.json")
    for i in range(4):
        row = dict(call=i, warmup=i == 0, status="ERROR")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if (batch / "STOP").exists():
                    row["status"] = "INTERRUPTED"
                    raise KeyboardInterrupt
                preflight(batch, resources(n, 7*n if is_sparse else 0, is_sparse),
                          torch.cuda.mem_get_info(device)[0])
                host = matrix(fixture, job["case"], coo=True)
                x0 = np.load(fixture / "x.npy", allow_pickle=False)
                if "seed" in job:
                    x0 = np.random.default_rng(job["seed"]).standard_normal((n,13))
                from hashlib import sha256
                row["initial_sha256"] = sha256(x0.tobytes()).hexdigest()
                preflight(batch, resources(n, len(host[1]) if is_sparse else 0, is_sparse),
                          torch.cuda.mem_get_info(device)[0])
                if not is_sparse and not host.flags.writeable:
                    host = np.array(host)
                torch.cuda.reset_peak_memory_stats(device)
                free, total = torch.cuda.mem_get_info(device)
                row.update(free_bytes=free, capacity_bytes=total)
                torch.cuda.synchronize(device)
                start = perf_counter()
                a = (torch.sparse_coo_tensor(*host, (n,n), device=device).coalesce()
                     if is_sparse else torch.as_tensor(host, device=device))
                x = torch.as_tensor(x0, device=device)
                next_check = 0.

                def track(state):
                    nonlocal next_check
                    row.update(iterations=state.ivars["istep"], native_count=state.ivars["converged_count"])
                    now = perf_counter()
                    if now >= next_check:
                        next_check = now + .25
                        if (batch / "STOP").exists():
                            raise KeyboardInterrupt

                torch.cuda.synchronize(device)
                begin = perf_counter()
                with torch.no_grad():
                    e, v = solver.lobpcg(a, k=8, X=x, largest=largest, niter=900, tol=meta["tol"],
                                          method="ortho", tracker=track)
                torch.cuda.synchronize(device)
                row["solver_seconds"] = perf_counter() - begin
                require(e.device == v.device == device and e.dtype == v.dtype == torch.float64,
                        "Returned tensor device or precision mismatch")
                e, v = e.cpu().numpy(), v.cpu().numpy()
                row["total_seconds"] = perf_counter() - start
                row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                np.savez(batch / f"call-{i}.npz", values=e, vectors=v)
                row["status"] = "RETURNED"
                del a, x, host, e, v
            except KeyboardInterrupt:
                row["status"] = "INTERRUPTED"
            except Exception:
                row["error"] = format_exc()
            row["warnings"] = [str(w.message) for w in caught]
        save(batch / f"call-{i}.json", row)
        if row["status"] != "RETURNED":
            return 2
        if i == 0 and job.get("stop_after_warmup"):
            return QUALIFICATION_INTERRUPTED
    return 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "--compatibility":
        import json
        print(json.dumps(compatible(), indent=2))
    else:
        sys.exit(execute(Path(sys.argv[1])))
