"""Isolated solver worker. Receives operators and starting blocks only."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter, sleep
import warnings


def resolve_device(request):
    import torch

    device = torch.device(request)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def validate_result_device(values, vectors, expected):
    if values.device != expected or vectors.device != expected:
        raise ValueError(
            f"Unexpected result devices: values={values.device}, vectors={vectors.device}, expected={expected}"
        )


def main(root):
    account = None
    if (root/"WAIT_FOR_GO").exists():
        account = subprocess.check_output(["whoami.exe"],text=True).strip()
        expected = (root/"expected-account.txt").read_text(encoding="utf-8")
        if account.casefold()!=expected.casefold():
            raise RuntimeError("Worker account differs from configured identity")
        deadline=perf_counter()+180
        while not (root/"GO").exists():
            if (root/"STOP").exists() or perf_counter()>=deadline:
                raise RuntimeError("Worker startup cancelled")
            sleep(.1)
        for key in ("TEMP","TMP","TMPDIR","TORCH_HOME","TRITON_CACHE_DIR",
                    "TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH","XDG_CACHE_HOME"):
            directory=root/"state"/key
            directory.mkdir(parents=True,exist_ok=False)
            os.environ[key]=str(directory)
        os.environ["PATH"]=os.pathsep.join((str(Path(sys.base_prefix)),str(Path(sys.executable).parent),
                                          str(Path(os.environ["SystemRoot"])/"System32")))
    import numpy as np
    import torch

    task = json.loads((root/"worker.json").read_text(encoding="utf-8"))
    if account is not None:
        os.chdir(root)
    if sys.argv[2]=="upstream":
        lobpcg = torch.lobpcg
    else:
        spec = importlib.util.spec_from_file_location("candidate",root/"solver.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        lobpcg = module.lobpcg
    device = resolve_device(task["device"])
    cuda = device.type=="cuda"
    if torch.__version__!=task["torch"] or torch.version.git_version!=task["revision"]:
        raise RuntimeError("Pinned PyTorch version required")
    if cuda and torch.cuda.get_device_name(device)!="NVIDIA GeForce RTX 3060 Ti":
        raise RuntimeError("Pinned GPU required")

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    (root/"environment.json").write_text(json.dumps({"torch":torch.__version__,
        "torch_git":torch.version.git_version,"cuda_build":torch.version.cuda,
        "threads":torch.get_num_threads(),"device":str(device),"worker_account":account,
        "gpu":torch.cuda.get_device_name(device) if cuda else None}),encoding="utf-8")
    with (root/"worker-rows.jsonl").open("x",encoding="utf-8") as log:
        for job in task["jobs"]:
            row = {"id":job["id"],"status":"ERROR","solver_seconds":None,"total_seconds":None}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    if (root/"STOP").exists():
                        raise KeyboardInterrupt
                    if cuda:
                        free,total = torch.cuda.mem_get_info(device)
                        row.update(free_bytes=free, total_bytes=total)
                        if free<job["gpu_bytes"]:
                            row["status"]="SKIPPED"
                            raise MemoryError("Device preflight")
                        torch.cuda.reset_peak_memory_stats(device)
                    with np.load(root/job["input"],allow_pickle=False) as data:
                        host = [data["indices"],data["data"]] if job["sparse"] else [data["matrix"]]
                    initial = np.load(root/job["initial"],allow_pickle=False)
                    sync()
                    start = perf_counter()
                    a = (torch.sparse_coo_tensor(*host,(job["n"],job["n"]),device=device).coalesce()
                         if job["sparse"] else torch.as_tensor(host[0],device=device))
                    x = torch.as_tensor(initial,device=device)
                    counts = {}
                    next_check = 0.0

                    def track(worker):
                        nonlocal next_check
                        counts.update(iterations=worker.ivars["istep"],
                                      native_count=worker.ivars["converged_count"])
                        now = perf_counter()
                        if now>=next_check:
                            next_check = now+0.25
                            if (root/"STOP").exists():
                                raise KeyboardInterrupt

                    sync()
                    begin = perf_counter()
                    with torch.no_grad():
                        values,vectors = lobpcg(a,k=job["k"],X=x,largest=job["largest"],
                                               niter=job["cap"],tol=job["tol"],method="ortho",tracker=track)
                    sync()
                    row.update(counts,solver_seconds=perf_counter()-begin)
                    validate_result_device(values, vectors, device)
                    values,vectors = values.cpu().numpy(),vectors.cpu().numpy()
                    row["total_seconds"] = perf_counter()-start
                    np.savez(root/(job["id"]+".npz"),values=values,vectors=vectors)
                    row["status"]="RETURNED"
                    if cuda:
                        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    del a,x,values,vectors
                except KeyboardInterrupt:
                    row["status"]="INTERRUPTED"
                except Exception as error:
                    row["error"]=f"{type(error).__name__}: {error}"
                row["warnings"]=[str(w.message) for w in caught]
            log.write(json.dumps(row,allow_nan=False)+"\n")
            log.flush()
            if row["status"]=="INTERRUPTED":
                break


if __name__=="__main__":
    main(Path(sys.argv[1]))
