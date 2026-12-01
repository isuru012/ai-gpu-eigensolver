"""Private evaluation broker. An operator authorizes each GPU evaluation."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter, sleep

import numpy as np

from ai_lobpcg.inputs import (LIMITS_PATH, PACKAGE, VENDOR, stage_inputs,
                              validate_result)
from gpu_application.fixtures import digest
from gpu_autotune.run import atomic, lock
from gpu_baseline.common import read_json, write_json


def feedback(condition, rows, build):
    """Project an explicit public schema. No validator-dependent filtering."""
    result = {"build":build, "attempts":[]}
    for row in rows:
        if row["phase"]=="warmup":
            continue
        item = {key:row.get(key) for key in ("case","seed","repeat","status","solver_seconds","total_seconds")}
        if condition=="B":
            item.update(validation=row.get("validation"),native_count=row.get("native_count"),
                        iterations=row.get("iterations"))
        result["attempts"].append(item)
    return result


def manifest(root):
    return {p.relative_to(root).as_posix():{"sha256":digest(p),"bytes":p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name not in
            {"manifest.json",".lock","STOP"} and p.suffix!=".tmp"}


def verify_manifest(root):
    if read_json(root/"manifest.json")!=manifest(root):
        raise ValueError(f"Manifest mismatch: {root}")


def child(root, entry, budget, stop):
    if os.environ.get("LOBPCG_WORKER_ACCOUNT"):
        from ai_lobpcg.restricted import run
        return run(root,entry,budget,stop)
    start = perf_counter()
    with (root/"stdout.txt").open("wb") as out, (root/"stderr.txt").open("wb") as err:
        proc = subprocess.Popen([sys.executable,"-I",str(PACKAGE/"worker.py"),str(root),entry],
                                cwd=root,stdout=out,stderr=err)
        try:
            while proc.poll() is None:
                if stop.exists() or perf_counter()-start>=budget:
                    (root/"STOP").touch()
                    # Request exit through the iteration tracker before forced termination.
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    return "INTERRUPTED" if stop.exists() else "TIMEOUT",perf_counter()-start
                sleep(.1)
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
            return "INTERRUPTED",perf_counter()-start
    return ("OK" if proc.returncode==0 else "WORKER_ERROR"),perf_counter()-start


def evaluate(output, candidate, config, limits, device, budget, upstream=False, heldout=None, smoke=False, expected_jobs=None, prepared=False):
    if not prepared:
        output.mkdir(exist_ok=False)
        shutil.copyfile(candidate, output/"solver.py")
    started=datetime.now(timezone.utc).isoformat()
    code = (output/"solver.py").read_bytes()
    try:
        compile(code,"solver.py","exec")
        build = "OK"
    except (SyntaxError, ValueError) as error:
        build = "COMPILE_ERROR"
        (output/"build-error.txt").write_text(str(error),encoding="utf-8")
    rows, elapsed, state = [],0.0,build
    if build=="OK":
        if smoke:
            evaluate(output/"cpu-smoke",output/"solver.py",
                     dict(config,seeds=[71],warmups=0,repeats=1),limits,"cpu",60)
        with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as tmp:
            worker = Path(tmp)
            shutil.copyfile(output/"solver.py",worker/"solver.py")
            jobs,contexts = stage_inputs(worker,config,limits,device=="cpu",heldout)
            if expected_jobs is not None and jobs!=expected_jobs:
                raise ValueError("Staged workload hashes or solver settings differ from reproduction")
            write_json(output/"jobs.json",jobs)
            write_json(worker/"worker.json",{"device":device,"torch":read_json(VENDOR/"source.json")["version"],
                                            "revision":read_json(VENDOR/"source.json")["revision"],
                                            "jobs":jobs})
            state,elapsed = child(worker,"upstream" if upstream else "local",budget,output.parent/"STOP")
            for name in ("stdout.txt","stderr.txt","worker-rows.jsonl","environment.json","integrity.json"):
                if (worker/name).exists():
                    shutil.copyfile(worker/name,output/name)
            raw = {}
            if (worker/"worker-rows.jsonl").exists():
                for line in (worker/"worker-rows.jsonl").read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    raw[row["id"]]=row
            for job in jobs:
                row = dict(job)
                row.update(raw.get(job["id"],{"status":"NOT_RUN","solver_seconds":None,"total_seconds":None}))
                row["accepted"]=False
                if row["status"]=="RETURNED":
                    file = worker/(job["id"]+".npz")
                    shutil.copyfile(file,output/file.name)
                    try:
                        with np.load(file,allow_pickle=False) as data:
                            metrics = validate_result(contexts[job["id"]],data["values"],data["vectors"],limits)
                        row["validation"]=metrics
                        row["accepted"]=metrics["validation_status"]=="PASS" and row["native_count"]>=job["k"]
                    except (ValueError, KeyError, FloatingPointError) as error:
                        row["validation_error"]=str(error)
                rows.append(row)
    with (output/"attempts.jsonl").open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    result = dict(build=build,state=state,elapsed_seconds=elapsed,device=device,
                  valid=bool(rows) and all(r["accepted"] for r in rows),source_sha256=digest(output/"solver.py"),
                  started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/"summary.json",result)
    return result,rows


def history(root):
    for path in sorted(root.glob("proposal-*")):
        if path.is_dir():
            yield path


def checkpoint_interrupted(path, maximum):
    if not (path/"summary.json").exists():
        atomic(path/"summary.json",{"state":"INTERRUPTED","build":"UNKNOWN",
                                   "elapsed_seconds":maximum,"valid":False})
        atomic(path/"manifest.json",manifest(path))


def baseline(root, args, config, limits):
    root.mkdir(exist_ok=False,parents=True)
    reports=[]
    for name in ("upstream","local"):
        report,rows=evaluate(root/name,VENDOR/"solver.py",config,limits,args.device,
                             config["proposal_seconds"],upstream=name=="upstream")
        atomic(root/name/"manifest.json",manifest(root/name))
        reports.append((report,rows))
    if not all(x[0]["valid"] for x in reports):
        atomic(root/"baseline.json",{"passed":False,"device":args.device})
        atomic(root/"manifest.json",manifest(root))
        raise RuntimeError("Baseline reproduction failed the independent gates")
    from statistics import median
    comparisons={}
    paired=[]
    first,second=reports
    for (a,b) in zip(first[1],second[1],strict=True):
        if a["id"]!=b["id"] or a.get("iterations")!=b.get("iterations"):
            raise ValueError("Local replacement changed baseline iterations")
        with np.load(root/"upstream"/(a["id"]+".npz")) as u, np.load(root/"local"/(b["id"]+".npz")) as v:
            if not np.array_equal(u["values"],v["values"]) or not np.array_equal(u["vectors"],v["vectors"]):
                # Signs/rotations are immaterial when the reference subspace and values agree.
                q,_=np.linalg.qr(u["vectors"])
                z,_=np.linalg.qr(v["vectors"])
                if (np.max(abs(u["values"]-v["values"]))>limits["maximum_absolute_eigenvalue_error"]
                        or np.linalg.norm(z-q@(q.T@z),2)>1e-7):
                    raise ValueError("Local replacement changed baseline eigenpairs")
        paired.append({"id":a["id"],"case":a["case"],"phase":a["phase"],
                       "upstream":{key:a.get(key) for key in ("iterations","validation","solver_seconds",
                           "total_seconds","peak_allocated_bytes","peak_reserved_bytes")},
                       "local":{key:b.get(key) for key in ("iterations","validation","solver_seconds",
                           "total_seconds","peak_allocated_bytes","peak_reserved_bytes")}})
        if a["phase"]=="measurement":
            comparisons.setdefault(a["case"],[]).append(b["solver_seconds"]/a["solver_seconds"])
    atomic(root/"paired-comparison.json",paired)
    result={case:median(ratios) for case,ratios in comparisons.items()}
    accepted=all(x[0]["valid"] for x in reports)
    atomic(root/"baseline.json",{"passed":accepted,"device":args.device,"ratios_local_over_upstream":result,
                                "review_required":any(abs(x-1)>.2 for x in result.values()),
                                "protocol":config,"limits":limits,"source_sha256":first[0]["source_sha256"],
                                "identity":identity(config,limits)})
    atomic(root/"manifest.json",manifest(root))
    if not accepted:
        raise RuntimeError("Baseline reproduction failed")


def identity(config, limits):
    return {"protocol":config,"limits":limits,
            "protected_runtime_sha256":os.environ.get("LOBPCG_RUNTIME_SHA256"),
            "git":subprocess.check_output(["git","--git-dir=.git","--work-tree=.","rev-parse","HEAD"],text=True).strip(),
            "sources":{str(p):digest(p) for folder in ("ai_lobpcg","gpu_application","gpu_autotune",
                    "gpu_baseline","gpu_performance","gpu_convergence","validation")
                    for p in Path(folder).glob("*.py")}}


def submit(root,args,config,limits):
    if args.device=="cuda":
        if args.baseline is None:
            raise ValueError("CUDA proposal requires a separately verified reproduction")
        verify_manifest(args.baseline)
        record=read_json(args.baseline/"baseline.json")
        if (not record["passed"] or record["device"]!="cuda" or record["protocol"]!=config
                or record["limits"]!=limits or record["source_sha256"]!=digest(VENDOR/"solver.py")
                or record["identity"]!=identity(config,limits)):
            raise ValueError("Baseline certificate does not match this experiment")
    root.mkdir(parents=True,exist_ok=True)
    with lock(root/".lock"):
        if (root/"nomination.json").exists():
            raise ValueError("Session has been frozen")
        if (root/"STOP").exists():
            raise ValueError("Clear STOP before submitting another proposal")
        run = identity(config,limits)
        run.update(condition=args.condition, model=args.model,effort=getattr(args,"effort","medium"),device=args.device,
                   baseline_sha256=digest(args.baseline/"baseline.json") if args.baseline else None)
        if (root/"session.json").exists():
            if read_json(root/"session.json")!=run:
                raise ValueError("Session identity changed")
        else:
            atomic(root/"session.json",run)
        previous = list(history(root))
        for path in previous:
            checkpoint_interrupted(path,config["proposal_seconds"])
            verify_manifest(path)
        spent=sum(read_json(p/"summary.json")["elapsed_seconds"] for p in previous)
        if len(previous)>=config["proposals"] or spent>=config["gpu_seconds"]:
            raise ValueError("Session budget exhausted")
        parent = VENDOR/"solver.py"
        if args.parent:
            matches=[p for p in previous if p.name==args.parent and (p/"solver.py").is_file()]
            if len(matches)!=1:
                raise ValueError("Unknown parent snapshot")
            parent=matches[0]/"solver.py"
        path=root/f"proposal-{len(previous)+1:03d}"
        path.mkdir(exist_ok=False)
        try:
            shutil.copyfile(args.candidate,path/"solver.py")
            shutil.copyfile(parent,path/"parent.py")
            atomic(path/"proposal.json",dict(run,parent=args.parent or "baseline",
                                              parent_sha256=digest(parent)))
            before,after=(p.read_text(encoding="utf-8",errors="replace").splitlines(keepends=True)
                          for p in (parent,path/"solver.py"))
            (path/"change.diff").write_text("".join(difflib.unified_diff(before,after,"parent.py","solver.py")),
                                          encoding="utf-8")
            if args.transcript:
                shutil.copytree(args.transcript,path/"agent")
                model_info=read_json(path/"agent/model.json")
                argv=model_info["argv"]
                if argv[argv.index("--model")+1]!=args.model:
                    raise ValueError("Agent transcript model differs from experiment")
                if f'model_reasoning_effort="{run["effort"]}"' not in argv:
                    raise ValueError("Agent transcript effort differs from experiment")
                if model_info["outcome"]!=0:
                    atomic(path/"summary.json",dict(build="AGENT_ERROR",state="AGENT_ERROR",
                                                     elapsed_seconds=0,valid=False))
                    atomic(path/"feedback.json",feedback(args.condition,[],"AGENT_ERROR"))
                    print(path/"feedback.json")
                    return
            report,rows=evaluate(path,args.candidate,config,limits,args.device,
                                 min(config["proposal_seconds"],config["gpu_seconds"]-spent),
                                 smoke=args.device=="cuda", prepared=True,
                                 expected_jobs=read_json(args.baseline/"local/jobs.json")
                                 if args.device=="cuda" else None)
            packet=feedback(args.condition,rows,report["build"])
            if args.device=="cuda" and report["build"]=="OK":
                # Smoke outcomes never decide whether the timed GPU attempts run.
                smoke_rows=[json.loads(line) for line in (path/"cpu-smoke/attempts.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                if args.condition=="B":
                    packet["cpu_smoke"]=feedback("B",smoke_rows,"OK")
            atomic(path/"feedback.json",packet)
        except Exception as error:
            (path/"broker-error.txt").write_text(str(error),encoding="utf-8")
            raise
        finally:
            if path.exists():
                checkpoint_interrupted(path,config["proposal_seconds"])
                atomic(path/"manifest.json",manifest(path))
        print(path/"feedback.json")


def nominate(root, baseline_root):
    from statistics import geometric_mean, median
    if (root/"nomination.json").exists():
        raise ValueError("Session already frozen")
    verify_manifest(baseline_root)
    session=read_json(root/"session.json")
    if session["baseline_sha256"]!=digest(baseline_root/"baseline.json"):
        raise ValueError("Nomination baseline differs from session")
    def times(path):
        rows=[json.loads(line) for line in (path/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
        cases={r["case"] for r in rows if r["phase"]=="measurement"}
        return {case:median(r["total_seconds"] for r in rows if r["case"]==case and
                            r["phase"]=="measurement") for case in cases}
    base=times(baseline_root/"local")
    ranked=[(1.0,"baseline",VENDOR/"solver.py")]
    for p in history(root):
        verify_manifest(p)
        if read_json(p/"summary.json")["valid"]:
            values=times(p)
            if values.keys()!=base.keys():
                raise ValueError("Incomplete workload coverage")
            ranked.append((geometric_mean(values[c]/base[c] for c in base),p.name,p/"solver.py"))
    winner=min(ranked)
    atomic(root/"nomination.json",dict(slot=winner[1],relative_time=winner[0],
                                     solver=winner[2].resolve().as_posix(),sha256=digest(winner[2])))
    print(root/"nomination.json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["baseline","submit","verify","final","nominate"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--approve-gpu",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--condition",choices=["A","B"])
    parser.add_argument("--model")
    parser.add_argument("--effort",default="medium",choices=["low","medium","high"])
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--parent")
    parser.add_argument("--transcript",type=Path)
    parser.add_argument("--heldout",type=Path)
    parser.add_argument("--seal-sha256")
    args=parser.parse_args()
    if args.mode=="verify":
        if (args.output/"manifest.json").is_file():
            verify_manifest(args.output)
        else:
            sessions=list(history(args.output))
            if not sessions:
                parser.error("No proposal manifests")
            for path in sessions:
                verify_manifest(path)
        print("Verified")
        return
    if args.mode=="nominate":
        if args.baseline is None:
            parser.error("Nominate requires the reproduction directory")
        with lock(args.output/".lock"):
            nominate(args.output,args.baseline)
        return
    if args.device=="cuda" and not args.approve_gpu:
        parser.error("Manual GPU approval required")
    if args.device=="cuda" and args.pilot and not os.environ.get("LOBPCG_WORKER_ACCOUNT"):
        parser.error("GPU pilot requires a restricted worker account")
    config=read_json(PACKAGE/"protocol.json")
    limits=read_json(LIMITS_PATH)["independent_validation"]
    source=read_json(VENDOR/"source.json")
    for name in ("solver.py","LICENSE"):
        if digest(VENDOR/name)!=source[name]:
            raise ValueError("Vendored upstream source or license changed")
    if args.pilot:
        config.update(seeds=[71],repeats=2,proposals=2,gpu_seconds=300)
    if args.device=="cpu":
        config.update(seeds=[71],warmups=0,repeats=1)
    gpu_lock = lock(Path(tempfile.gettempdir())/"lobpcg-rtx3060ti.lock") if args.device=="cuda" else nullcontext()
    with gpu_lock:
        if args.mode=="baseline":
            baseline(args.output,args,config,limits)
        elif args.mode=="submit":
            if not (args.candidate and args.condition and args.model):
                parser.error("Submit requires candidate, condition and model")
            submit(args.output,args,config,limits)
        else:
            if not (args.candidate and args.heldout) or args.device!="cuda":
                parser.error("Final evaluation requires candidate and sealed holdout on CUDA")
            if args.seal_sha256 != digest(args.heldout/"seal.json"):
                parser.error("Final evaluation requires the preregistered seal commitment")
            config["seeds"]=read_json(args.heldout/"seal.json")["initial_seeds"]
            args.output.parent.mkdir(parents=True,exist_ok=True)
            _,_=evaluate(args.output,args.candidate,config,limits,args.device,config["proposal_seconds"],
                         heldout=args.heldout)
            atomic(args.output/"final-identity.json",dict(identity(config,limits),seal_sha256=args.seal_sha256))
            atomic(args.output/"manifest.json",manifest(args.output))

if __name__=="__main__":
    main()
