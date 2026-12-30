"""Protected Stage J batch staging, receipts, validation, and replay."""
from dataclasses import asdict
from inspect import getsource
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np

from phase3_calibrate.model import Costs,route
from precision_policy_search import config
from precision_policy_search.policy import Estimate,choose
from stage_j_holdout.payload import render
from phase3_profile.trace import lines
from precision_policy_search import experiment as e

h=e.stage_i.h
FILES=h.FILES+["exit.json","reservation.json","result.json"]


def profile(data):
    return Estimate(**{**data,"costs":Costs(**data["costs"])}) if data is not None else None


def payload(policy,job,estimate):
    if estimate is not None:
        # The calibration fitter can return NumPy scalars. Generated source
        # must contain language-native literals on every route, including fixed.
        values=asdict(estimate)
        costs=Costs(**{k:float(v) for k,v in values.pop("costs").items()})
        estimate=Estimate(costs,**{k:float(v) for k,v in values.items()})
    raw=json.dumps(policy,sort_keys=True)
    route_mode,source=render(raw,job["n"],job["sparse"],True,estimate)
    trace_mode="BoundedCost" if route_mode=="cost" else route_mode
    # Re-execute the full decision inside every worker solver interval.
    # Route selection during staging serves solely to pin the expected trace.
    suffix="\nfrom dataclasses import dataclass\nfrom math import isfinite\n"
    suffix+="\nFIELDS = "+repr(config.FIELDS)+"\n"
    suffix+="\n".join(getsource(fn) for fn in (config.unique_keys,config.parse,Costs,Estimate,route,choose))
    values=asdict(estimate) if estimate else None
    if values:
        cost=values.pop("costs")
        suffix+=f"\n_policy_calibration = Estimate(Costs(**{cost!r}), **{values!r})\n"
    else:
        suffix+="\n_policy_calibration = None\n"
    suffix+=f"""
_policy_solve = lobpcg
def lobpcg(a, **kwargs):
    selected, _ = choose({raw!r}, a.shape[0], a.is_sparse, True, _policy_calibration)
    if selected != {route_mode!r}:
        raise ValueError('Policy routing disagrees with pinned dispatch')
    return _policy_solve(a, **kwargs)
"""
    source+=suffix.encode("utf-8")
    compile(source,"solver.py","exec")
    return trace_mode,source


def worker_diagnostic(stderr):
    if not stderr.is_file():
        return dict(exception=None,frame=None)
    with stderr.open("rb") as stream:
        if stderr.stat().st_size>16384:
            stream.seek(-16384,2)
        tail=stream.read().decode("utf-8",errors="replace")
    frames=re.findall(r'File "[^"\r\n]*?([^\\/"]+\.py)", line (\d+), in ',tail)
    errors=re.findall(r'^([A-Za-z][A-Za-z0-9_]*(?:Error|Exception)|KeyboardInterrupt):?[^\r\n]*',tail,re.M)
    name=re.search(r"^NameError: name '([A-Za-z_][A-Za-z_0-9]{0,31})' is not defined\s*$",tail,re.M)
    frame=None
    if frames:
        filename,line=frames[-1]
        frame=f"{filename}:{line}" if filename in ("solver.py","worker.py") else f"Python line {line}"
    return dict(exception=errors[-1] if errors else None,frame=frame,undefined_name=name.group(1) if name else None)


def batch(folder,job,prepared,policy,estimate,reg,verify=False):
    """Only a registered operator, starting block and typed policy reach LobWorker."""
    from hashlib import sha256
    mode,source=payload(policy,job,estimate)
    task_job={**job,"mode":mode}
    reservation=dict(workload=task_job,policy=policy,payload=sha256(source).hexdigest(),
                     calibration=asdict(estimate) if estimate else None,registration=reg["pin"],
                     inputs={n:h.digest(prepared/n) for n in ("a.npz","x.npy","reference.npz","meta.json")})
    if folder.exists():
        h.require((folder/"manifest.json").is_file() and h.read(folder/"manifest.json")==h.seal(folder)
                  and set(h.seal(folder))==set(FILES),"Stage J partial batch requires reconciliation")
        saved=h.replay(folder,dict(batch=task_job,**{k:v for k,v in reservation.items()}),prepared,reg)
        return summaries(folder,saved)
    h.require(not verify,"Stage J batch absent")
    h.require(shutil.disk_usage(folder.parent).free>=5*h.G and h.free_host_bytes()>=8*h.G,"Stage J host preflight")
    folder.mkdir()
    h.save(folder/"reservation.json",dict(batch=task_job,**reservation))
    try:
        with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as nonce:
            work=Path(nonce)
            for name in ("a.npz","x.npy"):
                shutil.copyfile(prepared/name,work/name)
                h.require(h.digest(work/name)==reservation["inputs"][name],"Staged input identity")
            (work/"solver.py").write_bytes(source)
            h.require(h.digest(work/"solver.py")==reservation["payload"],"Staged payload identity")
            h.save(work/"worker.json",h.task(task_job,h.read(prepared/"meta.json")))
            start=time.monotonic()
            try:
                state,elapsed=h.restricted.run(work,"local",300,folder/"STOP")
            finally:
                for name in h.FILES:
                    if (work/name).is_file():
                        shutil.copyfile(work/name,folder/name)
            process=h.read(work/"trusted-process.json") if (work/"trusted-process.json").is_file() else {}
            exit_code=process.get("exit_code")
            diagnostic=worker_diagnostic(folder/"stderr.txt")
            h.save(folder/"exit.json",dict(state=state,seconds=elapsed,transport_seconds=time.monotonic()-start,
                                          process_exit_code=exit_code,diagnostic=diagnostic))
            if state!="OK" or type(exit_code) is not int or exit_code!=0:
                summary=" ".join(str(x) for x in diagnostic.values() if x)
                raise ValueError(f"Protected worker {state}, exit {exit_code}. "
                                 f"{summary or 'No Python traceback found'}. See private stderr for this batch.")
        result=h.check(folder,task_job,prepared,reg)
        h.save(folder/"result.json",result)
        h.save(folder/"manifest.json",h.seal(folder))
        return summaries(folder,result)
    except BaseException as exc:
        h.save(folder/"failure.json",dict(kind=type(exc).__name__,error=str(exc)))
        h.save(folder/"partial.json",h.seal(folder))
        raise


def summaries(folder,result):
    thresholds={"residual":h.LIMITS["maximum_absolute_residual"],
                "eigenvalue":h.LIMITS["maximum_absolute_eigenvalue_error"],
                "orthogonality":h.LIMITS["orthogonality_error_frobenius"]}
    out=[]
    for row,trace in zip(result["rows"][1:],lines(folder/"screen.jsonl")[1:]):
        r={**row}
        history=trace["working_norms"]
        points=sorted({0,len(history)//2,len(history)-1,*([trace["switch"]-1] if trace.get("switch") else [])})
        r["residual_trend"]=[dict(step=i+1,maximum=max(history[i])) for i in points]
        r["accuracy_margins"]={k:(row[k]/limit if row[k] is not None else None) for k,limit in thresholds.items()}
        r["switch_diagnostics"]=dict(mixed_steps=row["steps_mixed"],fp64_steps=row["steps64"],
                   trigger=trace.get("reason"),repair_seconds=trace.get("repair_s"),
                   checks=[dict(step=j,accurate=max(a),discrepancy=max(g)) for j,a,g in trace["history"]])
        out.append(r)
    return out


def cpu_canary(folder,reg,*,verify=False):
    """Exercise the actual protected transport before allowing any GPU batch."""
    from gpu_application.fixtures import validate
    n=42
    eigenvalues=np.linspace(.25,2,n)
    a=np.diag(eigenvalues)
    start=np.random.default_rng(41).standard_normal((n,13))
    job=dict(n=n,sparse=False,largest=True)
    task=h.task(job,dict(tol=5e-9))
    task["device"]="cpu"
    task["jobs"]=task["jobs"][:1]
    mode,source=payload({"family":"fp64"},job,None)
    if not folder.exists():
        h.require(not verify,"Missing protected CPU canary")
        folder.mkdir()
        h.save(folder/"reservation.json",dict(mode=mode,registration=reg["pin"]))
        with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as nonce:
            work=Path(nonce)
            np.savez(work/"a.npz",matrix=a)
            np.save(work/"x.npy",start)
            (work/"solver.py").write_bytes(source)
            h.save(work/"worker.json",task)
            try:
                state,elapsed=h.restricted.run(work,"local",90,folder/"STOP")
            finally:
                for name in h.FILES:
                    if (work/name).is_file():
                        shutil.copyfile(work/name,folder/name)
            h.save(folder/"exit.json",dict(state=state,seconds=elapsed))
            h.require(state=="OK","Protected CPU worker "+state)
        h.save(folder/"manifest.json",h.seal(folder))
    h.require(h.read(folder/"manifest.json")==h.seal(folder) and
              h.read(folder/"reservation.json")==dict(mode=mode,registration=reg["pin"]) and
              h.read(folder/"worker.json")==task and h.read(folder/"exit.json")["state"]=="OK",
              "Protected CPU canary archive")
    h.require(h.read(folder/"integrity.json")==dict(runtime_before=h.PIN,runtime_after=h.PIN,
                                                   validator_sha256=reg["validators"]),"CPU runtime identity")
    env=h.read(folder/"environment.json")
    h.require(env["device"]=="cpu" and env["worker_account"].lower().endswith("\\lobworker"),"CPU worker account")
    row,=lines(folder/"worker-rows.jsonl")
    h.require(row["status"]=="RETURNED" and 0<row["solver_seconds"]<=row["total_seconds"],"CPU timing receipt")
    order=np.arange(n-1,n-9,-1)
    with np.load(folder/"call-0.npz",allow_pickle=False) as pair:
        metrics=h.validation_fields(validate(a,pair["values"],pair["vectors"],eigenvalues[order],
                                    np.eye(n)[:,order],2.,h.LIMITS,True),row["native_count"])
    h.require(metrics["valid"],"CPU canary validation")
