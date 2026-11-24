"""Prepare, qualify, tune, profile and verify application LOBPCG workloads."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
import shutil
from pathlib import Path
import subprocess
from time import perf_counter
import warnings

import numpy as np
from scipy import sparse

from gpu_application.continuation import continuation
from gpu_application.fixtures import build, digest, validate
from gpu_application.dataset import export_dataset
from gpu_autotune.plan import array_digest, rank
from gpu_autotune.run import atomic, lock, records, telemetry
from gpu_baseline.common import read_json
from gpu_baseline.run import environment
from gpu_convergence.run import to_device
from gpu_performance.cases import estimate_bytes
from gpu_performance.run import BASELINE_CONFIG, free_host_bytes
from gpu_valid_baseline.trace import export_profile

CONFIG = Path(__file__).with_name("config.json")
MIB = 1024**2


def estimate(spec, ratio=1.6):
    n, k = spec["n"], spec["k"]
    nnz = spec.get("nnz", n*n)
    is_sparse = spec["family"] == "sparse"
    gpu = estimate_bytes(n, nnz, math.ceil(ratio*k), "coo" if is_sparse else "dense")
    # Sparse factor memory is pattern dependent. This allowance is not an upper bound.
    host = 512*MIB + (256*nnz + 128*n*k if is_sparse else 64*n*n)
    return {"gpu_bytes": gpu["modeled_total_bytes"]+512*MIB, "host_bytes":host}


def save_npz(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def load_fixture(root, spec):
    with np.load(root/"fixture.npz", allow_pickle=False) as data:
        n = spec["n"]
        a = data["matrix"] if "matrix" in data else sparse.csr_matrix(
            (data["data"],data["indices"],data["indptr"]),shape=(n,n))
        return a, data["values"],data["vectors"]


def prepare(root, spec, data, ratio=1.6):
    path = root/"fixture.json"
    if path.exists():
        return read_json(path)
    free = free_host_bytes()
    if free is not None and free < estimate(spec, ratio)["host_bytes"]:
        raise MemoryError("Host preflight")
    start = perf_counter()
    a, values, vectors, metadata = build(spec,data)
    arrays = dict(data=a.data,indices=a.indices,indptr=a.indptr) if sparse.issparse(a) else dict(matrix=a)
    file = root/"fixture.npz"
    save_npz(file, values=values,vectors=vectors,**arrays)
    metadata.update(sha256=digest(file), spec=spec, preparation_seconds=perf_counter()-start)
    atomic(path,metadata)
    return metadata


def native_tolerance(candidate, norm, limits):
    tol = candidate["tol"]
    if candidate.get("scaled"):
        tol = min(tol, limits["maximum_absolute_residual"] /
                  (2*norm*math.sqrt(1+limits["orthogonality_error_frobenius"])))
    return tol * candidate.get("tolerance_factor", 1)


def attempt(torch, device, root, fixture, meta, row, limits, ratio=1.6, mark=nullcontext):
    spec = row["workload"]
    candidate = row["candidate"]
    row.update(gpu_free_bytes=torch.cuda.mem_get_info(device)[0], host_free_bytes=free_host_bytes(),
               telemetry_before=telemetry())
    budget = estimate(spec, ratio)
    if row["gpu_free_bytes"] < budget["gpu_bytes"] or (
            row["host_free_bytes"] is not None and row["host_free_bytes"] < budget["host_bytes"]):
        row.update(status="SKIPPED", reason="Memory preflight")
        return
    a, ref, basis = fixture
    block = math.ceil(spec["k"]*candidate["ratio"])
    tol = native_tolerance(candidate, meta["norm"], limits)
    largest = spec["family"]=="kernel"
    row.update(block=block, native_tolerance=tol, largest=largest, precision="float64",
               input_sha256=meta["sha256"], gap=meta["gap"])
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    initial = np.random.default_rng(row["seed"]).standard_normal((block,spec["n"])).T.copy()
    row["initial_sha256"] = array_digest(initial)
    operator = to_device(torch,device,a)
    x = torch.as_tensor(initial,device=device)
    torch.cuda.synchronize(device)
    begin = perf_counter()
    row["upload_and_input_seconds"] = begin-start

    next_check = begin

    def tracker(worker):
        nonlocal next_check
        row.update(iterations=worker.ivars["istep"],native_count=worker.ivars["converged_count"],
                   native_a_norm=worker.fvars["A_norm"], native_b_norm=worker.fvars["B_norm"])
        now = perf_counter()
        if now >= next_check:
            next_check = now + 0.25
            if (root/"STOP").exists():
                raise KeyboardInterrupt

    with torch.no_grad(), mark("lobpcg_solve"):
        values,vectors = torch.lobpcg(operator,k=spec["k"],X=x,largest=largest,method="ortho",
                                      niter=candidate["cap"],tol=tol,tracker=tracker)
    torch.cuda.synchronize(device)
    solved = perf_counter()
    values,vectors=values.cpu().numpy(),vectors.cpu().numpy()
    copied = perf_counter()
    row.update(solver_wall_seconds=solved-begin, download_seconds=copied-solved,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    file = root/(row["attempt_id"]+".npz")
    save_npz(file, values=values,vectors=vectors)
    row.update(eigenpairs_file=file.name,eigenpairs_sha256=digest(file))
    check = perf_counter()
    try:
        row.update(validate(a,values,vectors,ref,basis,meta["norm"],limits,largest))
    except ValueError as error:
        row["validation_error"] = str(error)
        raise
    row["validation_seconds"] = perf_counter()-check
    native = row["native_count"]>=spec["k"]
    valid = native and row["validation_status"]=="PASS"
    row.update(native_converged=native, native_termination="CONVERGED" if native else
               "ITERATION_LIMIT" if row["iterations"]==candidate["cap"] else "UNKNOWN",
               status="VALID" if valid else "INVALID",
               reason=None if valid else "Independent gates failed" if row["failures"] else "Native stop not reached",
               end_to_end_wall_seconds=copied-start+row["validation_seconds"])
    if valid:
        row["time_to_valid_solution_seconds"] = row["end_to_end_wall_seconds"]


def verify(root, spec):
    manifest = read_json(root/"manifest.json")
    for name, entry in manifest.items():
        if digest(root/name)!=entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
    if records(root) != [json.loads(line) for line in (root/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]:
        raise ValueError("Ledger differs from checkpoints")
    fixture_path = root/"fixture.json"
    if not fixture_path.exists():
        print("Verified ledger without prepared fixture")
        return
    meta = read_json(fixture_path)
    if meta["spec"]!=spec or digest(root/"fixture.npz")!=meta["sha256"]:
        raise ValueError("Fixture provenance mismatch")
    a,ref,basis = load_fixture(root,spec)
    limits = read_json(root/"run.json")["limits"]
    count = 0
    for row in records(root):
        if "eigenpairs_file" not in row:
            continue
        file = root/row["eigenpairs_file"]
        if digest(file)!=row["eigenpairs_sha256"] or row["input_sha256"]!=meta["sha256"]:
            raise ValueError("Attempt provenance mismatch")
        with np.load(file,allow_pickle=False) as data:
            try:
                result = validate(a,data["values"],data["vectors"],ref,basis,meta["norm"],limits,row["largest"])
            except ValueError as error:
                if row.get("validation_error")!=str(error):
                    raise
            else:
                if result["validation_status"]!=row["validation_status"]:
                    raise ValueError("Revalidation disagrees")
        count += 1
    print(f"Verified {len(manifest)} files and revalidated {count} exports")


def trials(cfg, stage, candidates):
    seeds = cfg["seeds"]["heldout" if stage=="heldout" else stage]
    for candidate in candidates:
        if stage in ("confirm","heldout"):
            yield candidate,seeds[0],0,"warmup"
        for seed in seeds:
            for repeat in range(1,4 if stage in ("confirm","heldout") else 2):
                yield candidate,seed,repeat,"measurement"


def paired_trials(cfg, stage, candidates):
    """Alternate candidate order for repeated dense comparisons."""
    if stage not in ("confirm", "heldout"):
        yield from trials(cfg, stage, candidates)
        return
    seeds = cfg["seeds"][stage]
    for candidate in candidates:
        yield candidate,seeds[0],0,"warmup"
    for index,seed in enumerate(seeds):
        for repeat in range(1,4):
            order = candidates if (index+repeat)%2 else reversed(candidates)
            for candidate in order:
                yield candidate,seed,repeat,"measurement"


def run(args,cfg,spec,root):
    limits = read_json(BASELINE_CONFIG)["independent_validation"]
    ratio = max(c["ratio"] for c in cfg["candidates"])
    identity = dict(config=cfg,spec=spec,limits=limits,git=subprocess.check_output(
        ["git","--git-dir=.git","--work-tree=.","rev-parse","HEAD"],text=True).strip(),
        source={str(p):digest(p) for folder in ("gpu_application","gpu_autotune","gpu_baseline",
                "gpu_convergence","gpu_performance","gpu_valid_baseline","validation")
                for p in Path(folder).glob("*") if p.suffix in (".py",".json")})
    if args.continuation is not None:
        identity["continuation"] = args.continuation
    recovery = read_json(CONFIG.with_name("recovery.json")) if args.mode=="recovery" else None
    if args.recovery_source is not None:
        archive = read_json(CONFIG.with_name("recovery.json"))
        source = args.recovery_source
        original = read_json(source/"run.json")
        manifest = read_json(source/"manifest.json")
        for name in ("fixture.json", "fixture.npz", "run.json"):
            if digest(source/name)!=manifest[name]["sha256"]:
                raise ValueError(f"Recovery source checksum mismatch: {name}")
        original_meta = read_json(source/"fixture.json")
        if (original_meta["sha256"]!=archive["fixture_sha256"] or
                manifest["fixture.npz"]["sha256"]!=archive["fixture_sha256"] or
                original_meta["spec"]!=spec or original["limits"]!=limits):
            raise ValueError("Recovery fixture or acceptance gates differ from the archived experiment")
        identity["recovery"] = dict(config=archive, source=source.as_posix(),
                                    source_manifest_sha256=digest(source/"manifest.json"))
    provenance = root/"run.json"
    if provenance.exists() and read_json(provenance)!=identity:
        raise ValueError("Run identity changed")
    if not provenance.exists():
        atomic(provenance,identity)
    if (root/"STOP").exists():
        raise ValueError("Clear STOP before resuming")
    for row in records(root):
        if row["status"]=="RUNNING":
            row.update(status="INTERRUPTED", reason="Process exited before checkpoint")
            atomic(root/(row["attempt_id"]+".json"),row)

    def checkpoint(stage,candidate,seed,repeat,phase,work):
        rows = sorted((r for r in records(root) if r["stage"]==stage and r["candidate"]==candidate
                       and r["seed"]==seed and r["repeat"]==repeat),
                      key=lambda r: int(r["attempt_id"].rsplit("-",1)[-1]))
        if rows and rows[-1]["status"]!="INTERRUPTED" and stage!="prepare":
            return
        aid = f"attempt-{stage}-{candidate['id']}-{seed}-{repeat}-{len(rows)+1}"
        row = dict(attempt_id=aid,status="RUNNING",stage=stage,candidate=candidate,seed=seed,
                   repeat=repeat,phase=phase,workload=spec,time_to_valid_solution_seconds=None,
                   git_commit=identity["git"],started_utc=datetime.now(timezone.utc).isoformat())
        path = root/(aid+".json")
        atomic(path,row)
        interrupted = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                work(row)
            except KeyboardInterrupt:
                row.update(status="INTERRUPTED",reason="Stop requested")
                interrupted = True
            except (MemoryError, FileNotFoundError) as error:
                row.update(status="SKIPPED",reason=str(error))
            except Exception as error:
                row.update(status="ERROR",reason=f"{type(error).__name__}: {error}")
        row["finished_utc"] = datetime.now(timezone.utc).isoformat()
        row["warnings"] = [str(w.message) for w in caught]
        atomic(path,row)
        print(aid,row["status"],flush=True)
        if interrupted:
            raise KeyboardInterrupt

    if not (root/"fixture.json").exists():
        def setup(row):
            if args.recovery_source is None:
                prepare(root,spec,args.data,ratio)
            else:
                free = free_host_bytes()
                if free is not None and free < estimate(spec, ratio)["host_bytes"]:
                    raise MemoryError("Host preflight")
                temp = root/"fixture.tmp"
                shutil.copyfile(source/"fixture.npz",temp)
                if digest(temp)!=archive["fixture_sha256"]:
                    raise ValueError("Copied fixture checksum mismatch")
                temp.replace(root/"fixture.npz")
                atomic(root/"fixture.json",original_meta)
            row["status"]="PREPARED"
        checkpoint("prepare",{"id":"cpu-reference"},42,1,"setup",setup)
    if not (root/"fixture.json").exists() or args.mode=="prepare":
        return
    meta = read_json(root/"fixture.json")
    if digest(root/"fixture.npz")!=meta["sha256"]:
        raise ValueError("Fixture checksum mismatch")
    free = free_host_bytes()
    if free is not None and free < estimate(spec, ratio)["host_bytes"]:
        raise MemoryError("Host preflight before fixture load")
    import torch
    device = torch.device("cuda:0")
    if str(torch.__version__)!=cfg["torch"] or not torch.cuda.is_available():
        raise RuntimeError("Pinned CUDA wheel required")
    env = environment(torch,device)
    if env["gpu_name"]!="NVIDIA GeForce RTX 3060 Ti":
        raise RuntimeError("Expected RTX 3060 Ti")
    ep = root/"environment.json"
    if ep.exists():
        prior = read_json(ep)
        for key in ("gpu_uuid","packages","torch_git_version","nvidia_smi_devices"):
            if env[key]!=prior[key]:
                raise ValueError(f"Environment changed: {key}")
    else:
        atomic(ep,env)
    fixture = load_fixture(root,spec)
    control = cfg["candidates"][0]
    anchors = set(cfg.get("anchors", [control["id"]]))

    def solve(row):
        try:
            attempt(torch,device,root,fixture,meta,row,limits,ratio)
        finally:
            row["telemetry_after"] = telemetry()

    if recovery is not None:
        for candidate in recovery["candidates"]:
            if (root/"STOP").exists():
                return
            checkpoint("recovery",candidate,recovery["seed"],1,"diagnostic",solve)
        return

    if args.mode=="profile":
        selection = read_json(root/"selection.json")
        winner = selection["winner"]
        if winner is None:
            raise ValueError("No fully valid confirmed setting to profile")
        candidate = next(c for c in cfg["candidates"] if c["id"]==winner)

        def capture(row):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                     torch.profiler.ProfilerActivity.CUDA], profile_memory=True) as profiler:
                solve(row)
            target = root/row["attempt_id"]
            target.mkdir()
            row["profile_status"] = export_profile(profiler,target,True)
        checkpoint("profile",candidate,cfg["seeds"]["confirm"][0],1,"profile",capture)
        return

    if args.mode=="heldout":
        if not args.candidate:
            raise ValueError("Supply a frozen candidate with --candidate")
        selected = [c for c in cfg["candidates"] if c["id"] in {control["id"],args.candidate}]
        holdout = {"candidate":args.candidate}
        path = root/"heldout-selection.json"
        if path.exists() and read_json(path)!=holdout:
            raise ValueError("Held-out selection changed")
        if not path.exists():
            atomic(path,holdout)
        checkpoint("heldout-qualification",control,cfg["seeds"]["qualify"][0],1,"qualification",solve)
        if not any(r["stage"]=="heldout-qualification" and r["status"]=="VALID" for r in records(root)):
            print("Held-out control did not qualify. Timing comparison blocked.")
            return
    else:
        selected = [control]
    for stage in (["heldout"] if args.mode=="heldout" else
                  ["qualify"] if args.mode=="qualify" else ["qualify","screen","confirm"]):
        if stage=="screen":
            if not any(r["status"]=="VALID" and r["stage"]=="qualify" for r in records(root)):
                print(f"{control['id']} did not qualify. Performance tuning blocked.")
                return
            selected = cfg["candidates"]
        if stage=="confirm":
            scores = rank([r for r in records(root) if r["stage"]=="screen"
                           and r["status"]!="INTERRUPTED"],spec["family"])
            promoted = anchors | {s["candidate"] for s in
                                  [s for s in scores if s["valid"] and s["candidate"] not in anchors]
                                  [:1 if args.dense else 2]}
            selected = [c for c in cfg["candidates"] if c["id"] in promoted]
        schedule = paired_trials if args.dense else trials
        for candidate,seed,repeat,phase in schedule(cfg,stage,selected):
            if (root/"STOP").exists():
                return
            checkpoint(stage,candidate,seed,repeat,phase,solve)
        if stage=="confirm":
            scores = rank([r for r in records(root) if r["stage"]=="confirm" and
                           r["phase"]=="measurement" and r["status"]!="INTERRUPTED"],spec["family"])
            control_valid = any(s["candidate"]==control["id"] and s["valid"]==6 for s in scores)
            winner = next((s["candidate"] for s in scores if s["valid"]==6),None) if control_valid else None
            decision = {"scores":scores,"winner":winner,"reference":control["id"]}
            selection = root/"selection.json"
            if args.dense and selection.exists() and read_json(selection)!=decision:
                raise ValueError("Dense selection changed after freezing")
            atomic(selection,decision)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",nargs="?",type=Path)
    parser.add_argument("--case")
    parser.add_argument("--mode",choices=["prepare","qualify","tune","profile","heldout","verify","recovery"],default="qualify")
    parser.add_argument("--data",type=Path,default=Path("artifacts/application-inputs"))
    parser.add_argument("--candidate")
    parser.add_argument("--recovery-source",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--dense",action="store_true")
    parser.add_argument("--continue-from",type=Path)
    parser.add_argument("--plan",action="store_true")
    args=parser.parse_args()
    cfg=read_json(CONFIG)
    if args.dense:
        if args.mode=="recovery":
            parser.error("Historical recovery is separate from the dense campaign")
        dense = read_json(CONFIG.with_name("dense.json"))
        cfg.update(dense)
        allowed = {*dense["development"],dense["heldout"],dense["stress"]}
        cfg["workloads"] = [s for s in cfg["workloads"] if s["id"] in allowed]
    ratio = max(c["ratio"] for c in cfg["candidates"])
    cases=[s for s in cfg["workloads"] if args.case in (None,s["id"])]
    if not cases:
        parser.error("Unknown case")
    args.continuation = None
    if args.continue_from is not None:
        if not args.dense or args.mode!="heldout" or args.case!="fashion8192" or args.candidate:
            parser.error("Continuation requires dense Fashion 8192 heldout mode and uses its frozen candidate")
        if args.output and args.output.resolve().is_relative_to(args.continue_from.resolve()):
            parser.error("Continuation output must be outside the historical campaign")
        args.continuation = continuation(args.continue_from,cfg,cases[0],
                                         read_json(BASELINE_CONFIG)["independent_validation"])
        args.candidate = args.continuation["frozen_candidate"]
    if args.plan:
        print(json.dumps(dict(config=cfg, continuation=args.continuation, recovery=read_json(CONFIG.with_name("recovery.json")) if args.mode=="recovery" else None,
                              limits=read_json(BASELINE_CONFIG)["independent_validation"],
                              estimates={s["id"]:estimate(s, ratio) for s in cases}),indent=2))
        return
    if not args.output or len(cases)!=1:
        parser.error("Select a case and output directory")
    if args.mode=="recovery" and (args.recovery_source is None or
            args.case!=read_json(CONFIG.with_name("recovery.json"))["case"]):
        parser.error("Recovery requires the configured case and --recovery-source")
    if args.recovery_source is not None and not (args.mode=="recovery" or args.dense and args.case=="fashion2048"):
        parser.error("Archived fixture is only supported by recovery and dense fashion2048")
    if args.dense and args.case=="fashion2048" and args.mode in ("prepare","qualify","tune") and args.recovery_source is None:
        parser.error("The dense 2048 comparison requires its archived fixture via --recovery-source")
    if args.mode=="heldout" and args.candidate not in {c["id"] for c in cfg["candidates"]}:
        parser.error("Select a frozen candidate from the configuration")
    if cases[0].get("heldout") and args.mode in ("qualify","tune","profile"):
        parser.error("Held-out workloads are reserved for final evaluation")
    if args.mode!="verify" and not args.resume:
        args.output.mkdir(parents=True,exist_ok=False)
    with lock(args.output/".lock"):
        if args.mode=="verify":
            verify(args.output,cases[0])
        else:
            try:
                run(args,cfg,cases[0],args.output)
            finally:
                export_dataset(args.output)


if __name__=="__main__":
    main()
