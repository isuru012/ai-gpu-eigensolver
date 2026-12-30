"""Sequential three-call Stage M worker; imports CUDA only inside main."""
import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from stage_k.common import digest, read, require, save
from stage_l.run import estimate, fixtures, operator
from stage_m.policy import payload


def main(batch):
    import torch
    torch.set_num_threads(1)
    job = read(batch / "reservation.json")
    folder = Path(job["fixture"])
    m = fixtures(folder)
    require(torch.__version__ == "2.11.0+cu126" and torch.version.cuda == "12.6"
            and torch.version.git_version == "70d99e998b4955e0049d13a98d77ae1b14db1f45"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8,6)
            and torch.cuda.get_device_name(0).endswith("RTX 3060 Ti"), "RTX 3060 Ti runtime identity")
    require(not os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"), "External TF32 override")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    free, capacity = torch.cuda.mem_get_info()
    eligible = free >= estimate(m, True)
    mode, code = payload(job["label"], m, eligible, job["cost"], job["fit"])
    require(free >= estimate(m, mode != "M0"), "Live VRAM gate")
    from stage_l_analysis.preflight import available_host
    require(available_host() >= 2 * estimate(m, mode != "M0"), "Live host memory gate")
    path = batch / "solver.py"
    with path.open("xb") as out:
        out.write(code)
    save(batch / "environment.json", dict(gpu=torch.cuda.get_device_name(0), free=free, capacity=capacity,
        revision=torch.version.git_version, torch=torch.__version__, eligible=eligible, mode=mode,
        solver_sha256=digest(path)))
    spec = importlib.util.spec_from_file_location("stage_m_solver", path)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    cpu = operator(folder, m)
    block = np.load(folder / "x.npy", allow_pickle=False)
    for i in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        a = (torch.sparse_coo_tensor(*cpu, (m["n"],m["n"]),device="cuda").coalesce()
             if m["sparse"] else torch.as_tensor(cpu, device="cuda"))
        x = torch.as_tensor(block, device="cuda")
        counts = {}
        def track(w):
            counts.update(iterations=w.ivars["istep"], native=w.ivars["converged_count"])
        torch.cuda.synchronize()
        before = perf_counter()
        with torch.no_grad():
            e,v = solver.lobpcg(a,k=8,X=x,largest=False,niter=900,tol=m["tol"],method="ortho",tracker=track)
        torch.cuda.synchronize()
        seconds = perf_counter()-before
        require(e.device == v.device == torch.device("cuda",0) and e.dtype == v.dtype == torch.float64,
                "FP64 CUDA export required")
        values, vectors = e.cpu().numpy(), v.cpu().numpy()
        total = perf_counter()-start
        np.savez(batch/f"call-{i}.npz", values=values, vectors=vectors)
        save(batch/f"call-{i}.json",dict(**counts,call=i,warmup=i==0,solver_seconds=seconds,total_seconds=total,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
        print(f"{job['label']} call {i+1}/3: {seconds:.3f}s solver", flush=True)
        del a,x,e,v


if __name__ == "__main__":
    main(Path(sys.argv[1]))

