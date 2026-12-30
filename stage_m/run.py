"""Prepare, verify and resume the prospective 96-slot Stage M schedule."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np
from stage_k.common import GIB, ROOT, digest, inventory, read, require, save
from stage_k.lock import lock
from stage_l.run import estimate, fixtures, validate_export
from stage_l.package import pins
from stage_l.design import FROZEN
from stage_l_ablation.cloud_session import unpack
from stage_m.fixtures import RECIPES, prepare_split
from stage_m.policy import fit, payload

METHODS = {"development": ("M0","F17"), "holdout": ("M0","F17","F25","K","R","M")}
TIMEOUT = 600


def sources():
    module = ROOT/"stage_m"
    return {**pins(), "stage_l_analysis/preflight.py": digest(ROOT/"stage_l_analysis/preflight.py"), **{f"stage_m/{name}": digest(module/name)
                         for name in ("run.py","fixtures.py","policy.py","worker.py")}}


def schedule(split):
    rows = []
    for i, (name, _, _, _, _) in enumerate(RECIPES[split]):
        labels = METHODS[split]
        rot = i % len(labels)
        rows.extend(dict(name=name,label=label) for label in labels[rot:]+labels[:rot])
    return rows


def prepare(root, frozen):
    require(digest(frozen) == FROZEN["local"], "Frozen K-local cost identity")
    root.mkdir()
    shutil.copyfile(frozen, root/"K-local.json")
    dev = prepare_split(root/"development", "development")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        directory = Path(temp)
        holdout = prepare_split(directory/"holdout", "holdout")
        with tarfile.open(root/"holdout.tar", "x:") as archive:
            archive.add(directory/"holdout", arcname="holdout")
    save(root/"design.json", dict(development=dev,holdout=holdout,holdout_archive=digest(root/"holdout.tar"),
                                  budget=96,k_local=FROZEN["local"],
                                  plans={s:schedule(s) for s in METHODS},sources=sources()))


def check(root):
    design = read(root/"design.json")
    require(design["budget"] == 96 and design["plans"] == {s:schedule(s) for s in METHODS}
            and design["sources"] == sources() and design["k_local"] == FROZEN["local"]
            and digest(root/"K-local.json") == FROZEN["local"], "Stage M identity mismatch")
    require(sum(len(rows)*3 for rows in design["plans"].values()) == 96, "Changed budget")
    require(set(design["development"]) == {r[0] for r in RECIPES["development"]}
            and set(design["holdout"]) == {r[0] for r in RECIPES["holdout"]}, "Fixture coverage")
    for name, _, _, _, _ in RECIPES["development"]:
        folder = root/"development"/name
        fixtures(folder)
        require(digest(folder/"manifest.json") == design["development"][name], "Development fixture changed")
    return design


def host_preflight(root):
    from stage_l_analysis.preflight import available_host
    out = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,memory.free",
                                   "--format=csv,noheader,nounits"],text=True)
    name, free = out.strip().split(",")
    budget = max(estimate({"n":8192,"nnz":8192**2,"sparse":False,"block":13}, True),
                 estimate({"n":71*83,"nnz":5*71*83,"sparse":True,"block":13}, True))
    require(name.endswith("RTX 3060 Ti") and int(free.strip())*2**20 >= budget
            and available_host() >= 2*budget and shutil.disk_usage(root).free >= 2*GIB,
            "Live GPU, host memory or disk gate")
    print(f"Live memory gate passed ({budget/GIB:.2f} GiB GPU / {2*budget/GIB:.2f} GiB host)")


def seal(batch, job, state):
    folder = Path(job["fixture"])
    meta = fixtures(folder)
    log = batch/"screen.jsonl"
    traces = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    rows = []
    for i in range(3):
        receipt = batch/f"call-{i}.json"
        if not receipt.exists():
            rows.append(dict(call=i,warmup=i==0,label=job["label"],status="NOT_RUN",execution=state))
            continue
        row = read(receipt)
        trace = traces[i]
        require(row["call"]==i and row["warmup"]==(i==0) and trace["index"]==i+1
                and trace["backend"]=="ieee" and 0 < row["solver_seconds"] <= row["total_seconds"],
                "Timing or trace identity mismatch")
        switch = trace.get("switch") or 0
        finish = trace.get("steps64",row["iterations"])
        require(switch+finish==row["iterations"],"Precision phase counts")
        begin = time.perf_counter()
        metrics = validate_export(folder,meta,batch/f"call-{i}.npz")
        duration = time.perf_counter()-begin
        status = ("NONCONVERGED" if row["native"]<8 else "INVALID"
                  if metrics["failures"] or metrics["subspace_sine"] is None else "VALID")
        forecasts = trace.get("forecasts",[])
        actual = next((f["fp64_now"]-finish for f in forecasts if f["step"]==switch),None)
        rows.append(dict(**row,label=job["label"],status=status,execution=state,metrics=metrics,
            switch=switch,finish=finish,mode=trace["mode"],trigger=trace.get("reason"),forecasts=forecasts,
            forecast_error_at_switch=actual,checks=len(trace.get("history",[])),
            validation_seconds=duration,valid_seconds=row["total_seconds"]+duration if status=="VALID" else None))
    if not (batch/"results.json").exists():
        save(batch/"results.json",rows)
    else:
        old=read(batch/"results.json")
        for fresh, prior in zip(rows,old,strict=True):
            require({k:v for k,v in fresh.items() if k not in ("validation_seconds","valid_seconds")}==
                    {k:v for k,v in prior.items() if k not in ("validation_seconds","valid_seconds")},
                    "Interrupted seal differs from saved results")
    save(batch/"manifest.json",inventory(batch,("manifest.json",)))


def inspect_batch(batch, job, revalidate=False):
    require(read(batch/"reservation.json")==job, "Reservation identity")
    require(read(batch/"manifest.json")==inventory(batch,("manifest.json",)), "Batch integrity")
    rows = read(batch/"results.json")
    require([r["call"] for r in rows] == [0,1,2],"Slot identity")
    if any(r["status"]!="NOT_RUN" for r in rows):
        folder = Path(job["fixture"])
        m = fixtures(folder)
        env = read(batch/"environment.json")
        mode, code = payload(job["label"], m, env["eligible"], job["cost"], job["fit"])
        require(mode==env["mode"] and code==(batch/"solver.py").read_bytes()
                and env["solver_sha256"]==digest(batch/"solver.py"),"Payload identity")
        if revalidate:
            for r in rows:
                if r["status"]=="NOT_RUN":
                    continue
                current=validate_export(folder,m,batch/f"call-{r['call']}.npz")
                decision = ("NONCONVERGED" if r["native"] < 8 else "INVALID"
                            if current["failures"] or current["subspace_sine"] is None else "VALID")
                require(r["status"]==decision and r["valid_seconds"]==
                        (r["total_seconds"]+r["validation_seconds"] if decision=="VALID" else None),
                        "Validation gate or timing drift")
                for key,value in current.items():
                    if value is None or isinstance(value, (str, bool)) or key=="failures":
                        require(value==r["metrics"][key],"Validation result drift")
                    else:
                        np.testing.assert_allclose(value,r["metrics"][key],rtol=1e-7,atol=1e-14)
    return rows


def open_holdout(root, design):
    folder = root/"holdout"
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            unpack(root/"holdout.tar",stage,design["holdout_archive"])
            (stage/"holdout").rename(folder)
    require({p.name for p in folder.iterdir()}==set(design["holdout"]), "Holdout membership")
    for name,pin in design["holdout"].items():
        f=folder/name
        fixtures(f)
        require(digest(f/"manifest.json")==pin,"Holdout identity")


def run(root, action, minutes, stopped=False):
    root=root.resolve()
    design=check(root)
    if (root/"holdout").exists():
        require((root/"frozen-policy.json").exists(),"Unsealed holdout before freeze")
    if action=="plan":
        require(digest(root/"holdout.tar")==design["holdout_archive"], "Holdout commitment")
        print("24 development + 72 sealed holdout slots; no GPU work")
        print("Predicted peak 2.78 GiB GPU / 5.56 GiB host; keep 2 GiB free after fixture preparation.")
        return
    with lock(root/".lock"):
        registered=root/"registration.json"
        identity=dict(design=digest(root/"design.json"), absolute_path=str(root))
        if action=="run" and not registered.exists():
            host_preflight(root)
            save(registered,identity)
        require(read(registered)==identity, "Execution registration drift")
        deadline=time.time()+60*minutes
        cost=read(root/"K-local.json")
        grouped={}
        bindings={}
        revalidate=action=="verify"
        for split in METHODS:
            fitted={}
            if split=="holdout":
                fitted=fit(grouped)
                freeze=dict(fit=fitted, development=bindings, design=identity["design"])
                pin=root/"frozen-policy.json"
                if not pin.exists():
                    require(action=="run","Missing pre-holdout freeze")
                    save(pin,freeze)
                require(read(pin)==freeze, "Frozen fit or development evidence changed")
                open_holdout(root, design)
            output=root/f"runs-{split}"
            output.mkdir(exist_ok=True)
            plan=design["plans"][split]
            observed={p.name for p in output.glob("batch-*")}
            require(observed <= {f"batch-{i:03}" for i in range(len(plan))},"Unexpected batch")
            for i,spec in enumerate(plan):
                batch=output/f"batch-{i:03}"
                f=root/split/spec["name"]
                job=dict(**spec, fixture=str(f), fixture_pin=design[split][spec["name"]], cost=cost,fit=fitted)
                if batch.exists() and not (batch/"manifest.json").exists():
                    require(action=="reconcile" and stopped,"Open reservation; verify worker exit and reconcile")
                    require(read(batch/"reservation.json")==job,"Interrupted reservation identity")
                    exit_file=batch/"exit.json"
                    if not exit_file.exists():
                        save(exit_file,dict(state="INTERRUPTED",code=None))
                    seal(batch,job,read(exit_file)["state"])
                    return
                if not batch.exists():
                    require(not any(f"batch-{n:03}" in observed for n in range(i+1,len(plan))),
                            "Noncontiguous reservations")
                    if action=="reconcile":
                        return
                    require(action=="run","Incomplete run")
                    if (root/"PAUSE").exists() or time.time()+TIMEOUT+30>=deadline:
                        print("Paused at batch boundary; resume from retained checkpoint")
                        return
                    batch.mkdir()
                    save(batch/"reservation.json",job)
                    print(f"{split} {i+1}/{len(plan)} | {spec['name']} {spec['label']}",flush=True)
                    with (batch/"worker.log").open("xb") as log:
                        child=subprocess.Popen([sys.executable,"-B","-m","stage_m.worker",str(batch)],stdout=log,stderr=subprocess.STDOUT)
                        save(batch/"process.json",dict(pid=child.pid,started=time.time()))
                        start=time.monotonic()
                        state="RETURNED"
                        try:
                            while child.poll() is None:
                                if time.monotonic()-start>=TIMEOUT:
                                    state="TIMEOUT"
                                    break
                                try:
                                    child.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    print(f"  {len(list(batch.glob('call-*.json')))}/3 returned | {time.monotonic()-start:.0f}s",flush=True)
                        except KeyboardInterrupt:
                            state="INTERRUPTED"
                        finally:
                            if child.poll() is None:
                                child.kill()
                            child.wait()
                    if state=="RETURNED" and child.returncode:
                        state="WORKER_ERROR"
                    save(batch/"exit.json",dict(state=state,code=child.returncode))
                    seal(batch,job,state)
                    if state!="RETURNED":
                        print(f"{state}: inspect {batch/'worker.log'} before manual resume")
                        return
                rows=inspect_batch(batch,job,revalidate)
                if split=="development":
                    bindings[batch.name]=digest(batch/"manifest.json")
                    group=grouped.setdefault(spec["name"],dict(family=fixtures(f)["family"]))
                    group[spec["label"]]=[r for r in rows if not r["warmup"]]
        print("96/96 slots sealed" + (" and independently revalidated" if revalidate else ""))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","plan","run","verify","reconcile"))
    p.add_argument("root",type=Path)
    p.add_argument("--frozen",type=Path,default=Path("stage-l-work/models/frozen-local.json"))
    p.add_argument("--minutes",type=int,default=45)
    p.add_argument("--worker-stopped",action="store_true")
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.root,args.frozen)
    else:
        run(args.root,args.action,args.minutes,args.worker_stopped)


