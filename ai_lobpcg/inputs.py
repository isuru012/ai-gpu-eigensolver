"""Build trusted development fixtures and independent validation contexts."""
from pathlib import Path

import numpy as np
from scipy import sparse

from ai_lobpcg.worker import __file__ as WORKER_PATH
from gpu_application.fixtures import digest, validate as dense_validate
from gpu_application.run import load_fixture, native_tolerance
from gpu_autotune.run import assess, fixture, records
from gpu_baseline.common import read_json
from gpu_performance.cases import estimate_bytes

PACKAGE = Path(WORKER_PATH).parent
VENDOR = PACKAGE/"vendor"
LIMITS_PATH = PACKAGE.parent/"gpu_baseline/benchmark.json"


def checked(path, name):
    entry = read_json(path/"manifest.json")[name]
    if digest(path/name)!=entry["sha256"]:
        raise ValueError(f"Historical manifest mismatch: {path/name}")
    return path/name


def workloads(config, limits):
    grid = Path(config["grid_archive"])
    source = next(r for r in records(grid) if r["stage"]=="holdout" and
                  r["workload"]["id"]=="grid-128x128" and r["candidate"]["id"]=="padded-scaled"
                  and r["status"]=="VALID")
    checked(grid,source["attempt_id"]+".json")
    checked(grid,source["input_file"])
    checked(grid,Path(source["input_file"]).with_suffix(".json").name)
    a,_,spectrum,ref,_,sha = fixture(source,grid)
    yield source["workload"],a,spectrum,ref,float(spectrum[-1]),source["block"],source["native_tolerance"],False,sha
    for name in ("fashion2048","fashion4096"):
        path = Path(config["fashion_archive"])/name
        meta = read_json(checked(path,"fixture.json"))
        checked(path,"fixture.npz")
        selection = read_json(checked(path,"selection.json"))
        if not any(s["candidate"]=="dense-reference-padded" and s["valid"]==s["attempts"]==6
                   for s in selection["scores"]):
            raise ValueError(f"Missing qualification evidence: {name}")
        spec = meta["spec"]
        a,values,basis = load_fixture(path,spec)
        candidate = next(c for c in read_json(checked(path,"run.json"))["config"]["candidates"]
                         if c["id"]=="dense-reference-padded")
        yield spec,a,values,basis,meta["norm"],13,native_tolerance(candidate,meta["norm"],limits),True,meta["sha256"]


def stage_inputs(root, config, limits, cpu_fixture=False, heldout=None):
    if cpu_fixture:
        n,k = 48,4
        spectrum = np.arange(1,n+1,dtype=float)
        inputs = [({"id":"cpu-diagonal","family":"rotated","k":k,"n":n},np.diag(spectrum),
                   spectrum[:k],np.eye(n)[:,:k],spectrum[-1],k,1e-10,False,None)]
    elif heldout is not None:
        from ai_lobpcg.holdout import load_sealed
        inputs = load_sealed(heldout, limits)
    else:
        inputs = workloads(config,limits)
    contexts,jobs = {},[]
    for spec,a,ref,basis,norm,width,tol,largest,sha in inputs:
        name,k = spec["id"],spec["k"]
        n = a.shape[0]
        is_sparse = sparse.issparse(a)
        if is_sparse:
            coo = a.tocoo()
            arrays = dict(indices=np.stack((coo.row,coo.col)).astype(np.int64),data=coo.data)
        else:
            arrays = dict(matrix=a)
        modeled = estimate_bytes(n,a.nnz if is_sparse else n*n,width,"coo" if is_sparse else "dense")
        operator = name+"-operator.npz"
        np.savez(root/operator,**arrays)
        operator_sha = digest(root/operator)
        for seed in config["seeds"]:
            initial = np.random.default_rng(seed).standard_normal((width,n)).T.copy()
            file = f"{name}-{seed}-initial.npy"
            np.save(root/file,initial)
            initial_sha = digest(root/file)
            for rep in range(config["warmups"]+config["repeats"]):
                aid = f"{name}-{seed}-{rep}"
                jobs.append(dict(id=aid,case=name,seed=seed,repeat=rep,n=n,k=k,cap=900,
                                 tol=tol,largest=largest,sparse=is_sparse,block=width,
                                 phase="warmup" if rep<config["warmups"] else "measurement",
                                 input=operator,initial=file,operator_sha256=operator_sha,
                                 initial_sha256=initial_sha,fixture_sha256=sha,
                                 gpu_bytes=modeled["modeled_total_bytes"]+512*1024**2))
                contexts[aid]=(spec,a,ref,basis,norm,largest)
    return jobs,contexts


def validate_result(context, values, vectors, limits):
    spec,a,ref,basis,norm,largest = context
    if spec["family"]=="grid":
        return assess({"workload":spec},a,ref,basis,values,vectors,limits)
    return dense_validate(a,values,vectors,ref,basis,norm,limits,largest)
