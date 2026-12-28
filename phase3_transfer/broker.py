"""Proposed Stage H qualification, using the protected four-call batch contract."""
from pathlib import Path
from hashlib import sha256
from statistics import median
import os
import shutil
import sys
import tempfile
import threading
import time

import numpy as np
from scipy import sparse
from scipy.linalg import subspace_angles

from phase3_gap import broker as gap
from phase3_profile.trace import lines
from gpu_application.fixtures import validate
from .fixtures import CASES, INPUTS, LIMITS, build

HERE = Path(__file__).resolve().parent
ORIGINAL_ROOT = gap.PRIVATE / "phase3-stage-h-v1"
ROOT = gap.PRIVATE / "phase3-stage-h-v2"
PREP = gap.PRIVATE / "phase3-stage-h-inputs-v1"
ORIGINAL_PIN = "8df26b4d9e61d3590d4fa8fabc57276921234eb21869ee00259c71eac1f89ddd"
PARTIAL_PIN = "5ca047550439cf1ca7d80f315daad6901ee9860395a1ee582f896a9d9a116def"
BROKER_KEY = str(Path("phase3_transfer") / "broker.py")
G = gap.G
PIN, REPO = gap.PIN, gap.REPO
MODES, FILES = gap.MODES, gap.FILES
staged, save, read, digest = gap.staged, gap.save, gap.read, gap.digest
reserve, seal, require = gap.reserve, gap.seal, gap.require
restricted, lock, free_host_bytes = gap.restricted, gap.lock, gap.free_host_bytes


def schedule():
    jobs = []
    for i, (case, (n, largest, sparse_input)) in enumerate(CASES.items()):
        order = MODES[i%4:] + MODES[:i%4]
        jobs.extend(dict(case=case,n=n,sparse=sparse_input,largest=largest,mode=mode) for mode in order)
    return jobs


def prepare():
    require((INPUTS/"thermal1.mtx").is_file() and
            (INPUTS/"train-images-idx3-ubyte.gz").is_file(), "Official sources required in artifacts/application-inputs")
    require(shutil.disk_usage(gap.PRIVATE).free >= 5*G and free_host_bytes() >= 8*G,
            "CPU preparation disk or RAM preflight")
    PREP.mkdir(exist_ok=False)
    for case, (_, _, sparse_input) in CASES.items():
        folder = PREP / case
        folder.mkdir()
        print("CPU reference",case,flush=True)
        try:
            a,x,e,u,meta = build(case)
            if sparse_input:
                coo = a.tocoo()
                np.savez(folder/"a.npz",indices=np.vstack((coo.row,coo.col)).astype(np.int64),data=coo.data)
            else:
                np.savez(folder/"a.npz",matrix=a)
            np.save(folder/"x.npy",x)
            np.savez(folder/"reference.npz",values=e,vectors=u)
            save(folder/"meta.json",meta)
        except BaseException as error:
            save(folder/"failure.json",dict(error=str(error),kind=type(error).__name__))
            raise
    save(PREP/"manifest.json", input_inventory())


def input_inventory():
    return {f"{case}/{name}":digest(PREP/case/name) for case in CASES
            for name in ("a.npz","x.npy","reference.npz","meta.json")}


def registration():
    reference = gap.registration()
    require(digest(gap.ROOT/"registration.json")==digest(gap.HERE/"registration.json")
            and read(gap.ROOT/"registration.json")==reference,"Stage G parent mismatch")
    require(read(PREP/"manifest.json")==input_inventory(),"Reference integrity")
    files = [*HERE.glob("*.py"), HERE/"Start.ps1",REPO/"STAGE_H_PROPOSED_PROTOCOL.md",REPO/"gpu_application/fixtures.py",
             REPO/"gpu_performance/cases.py",REPO/"gpu_convergence/analysis.py"]
    return dict(runtime=PIN, validators=reference["validators"],parent=digest(gap.ROOT/"registration.json"),
                hashes={**reference["hashes"], **{str(p.relative_to(REPO)):digest(p) for p in files}},
                inputs=digest(PREP/"manifest.json"),jobs=schedule(),limits=LIMITS,
                payloads={m:sha256(staged(m)).hexdigest() for m in MODES})


def task(job, meta):
    spec = gap.task(job["n"])
    for call in spec["jobs"]:
        call.update(sparse=job["sparse"],largest=job["largest"],tol=meta["tol"])
    return spec


def validation_fields(result, native_count):
    # The independent application validator returns flat scalar metrics.
    names = dict(residual="maximum_absolute_residual",
                 eigenvalue="maximum_absolute_eigenvalue_error",
                 orthogonality="orthogonality_error_frobenius")
    require(set(names.values()).union(("failures","validation_status","backward_errors","subspace_sine"))
            <= result.keys(),"Incomplete independent validation result")
    values = {key: result[name] for key, name in names.items()}
    violations = {names[key] for key, value in values.items()
                  if not np.isfinite(value) or value > LIMITS[names[key]]}
    require(set(result["failures"]) == violations and
            result["validation_status"] == ("FAIL" if violations else "PASS"), "Validator decision mismatch")
    backward = [v for v in result["backward_errors"] if v is not None]
    angle = result["subspace_sine"]
    gates = dict(native=native_count >= 8, rank=angle is not None and bool(np.isfinite(angle)),
                 accuracy=not violations)
    return dict(**{k: v if np.isfinite(v) else None for k,v in values.items()},
                backward=max(backward) if backward else None, subspace=angle,
                valid=all(gates.values()), gates=gates,
                reason=",".join(k for k,v in gates.items() if not v))


def check(folder, job, prepared, reg):
    meta = read(prepared/"meta.json")
    require(read(folder/"exit.json")["state"]=="OK" and read(folder/"worker.json")==task(job,meta),"Worker receipt")
    require(read(folder/"integrity.json")==dict(runtime_before=PIN,runtime_after=PIN,
                                               validator_sha256=reg["validators"]),"Integrity mismatch")
    env = read(folder/"environment.json")
    version = gap.screen.VERSION
    require(env["torch"]==version["version"] and env["torch_git"]==version["revision"] and
            env["gpu"]=="NVIDIA GeForce RTX 3060 Ti" and env["device"]=="cuda:0" and
            env["worker_account"].lower().endswith("\\lobworker"),"Environment mismatch")
    n = job["n"]
    with np.load(prepared/"a.npz",allow_pickle=False) as src:
        a = (sparse.coo_matrix((src["data"],src["indices"]),shape=(n,n)).tocsr()
             if job["sparse"] else src["matrix"])
    with np.load(prepared/"reference.npz",allow_pickle=False) as ref:
        values,basis = ref["values"],ref["vectors"]
    rows = lines(folder/"worker-rows.jsonl")
    traces = lines(folder/"screen.jsonl")
    require(all(row["status"]=="RETURNED" for row in rows), "Worker call did not return")
    require(len(rows)==len(traces)==4,"Incomplete calls or traces")
    for j,(row, trace) in enumerate(zip(rows,traces)):
        require(row["status"]=="RETURNED" and row["id"]==f"call-{j}" and trace["mode"]==job["mode"]
                and trace["backend"]=="ieee" and trace["index"]==j+1, "Call failed or identity mismatch")
        require(0 < row["solver_seconds"] <= row["total_seconds"] and
                0 < row["iterations"] <= 900 and np.shape(trace["working_norms"])==(row["iterations"],8)
                and np.isfinite(trace["working_norms"]).all()
                and row["free_bytes"]>=2*G and row["peak_reserved_bytes"]>=row["peak_allocated_bytes"]>0,
                "Timing, iteration or memory receipt")
        switch = trace.get("switch",0)
        if job["mode"] == "M0":
            require(trace["stages"][0]["steps"]==row["iterations"],"M0 iteration receipt")
        else:
            require(switch+trace["steps64"]==row["iterations"] and 0<switch<=450
                    and trace["products32"]>0 and not trace["cold"],"Mixed iteration receipt")
        start = time.perf_counter()
        with np.load(folder/(row["id"]+".npz"),allow_pickle=False) as export:
            fields = validation_fields(validate(a, export["values"], export["vectors"], values, basis,
                                                meta["norm"], LIMITS, job["largest"]), row["native_count"])
        elapsed = time.perf_counter()-start
        row.update(**fields,warmup=j==0,steps_mixed=switch,
                   steps64=row["iterations"]-switch,checks=len(trace["history"]),
                   validation_seconds=elapsed,valid_seconds=row["total_seconds"]+elapsed if fields["valid"] else None)
    return dict(batch=job,rows=rows)


def summarize(records):
    output = []
    for record in records:
        job = record["batch"]
        rows = [r for r in record["rows"] if not r["warmup"]]
        valid = sum(r["valid"] for r in rows)
        output.append(dict(**job,valid=valid,planned=3,
                           median_valid_seconds=median(r["valid_seconds"] for r in rows) if valid==3 else None,
                           median_solver_seconds=median(r["solver_seconds"] for r in rows),
                           median_total_seconds=median(r["total_seconds"] for r in rows)))
    baseline = {r["case"]:r["median_valid_seconds"] for r in output if r["mode"]=="M0"}
    for row in output:
        reference = baseline[row["case"]]
        cost = row["median_valid_seconds"]
        row["valid_speedup_vs_m0"] = reference / cost if reference is not None and cost is not None else None
    routed = [r for r in output if r["mode"]==("F17" if r["n"]>=4096 and not r["sparse"] else "M0")]
    return dict(results=output,size_policy_reuses=routed)
def collect(folder,b,data,reg):
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as tmp:
        work=Path(tmp)
        shutil.copyfile(data/"a.npz",work/"a.npz")
        shutil.copyfile(data/"x.npy",work/"x.npy")
        (work/"solver.py").write_bytes(staged(b["mode"]))
        require(digest(work/"solver.py")==reg["payloads"][b["mode"]],"Staged source")
        save(work/"worker.json",task(b,read(data/"meta.json")))
        start=time.monotonic()
        done=threading.Event()
        def progress():
            while not done.wait(10):
                log=work/"worker-rows.jsonl"
                count=len(log.read_bytes().splitlines()) if log.exists() else 0
                print(b,"worker receipts",count,"/4",round(time.monotonic()-start),"s")
        pulse=threading.Thread(target=progress,daemon=True)
        pulse.start()
        try:
            state,elapsed=restricted.run(work,"local",300,ROOT/"STOP")
        finally:
            done.set()
            pulse.join()
            for name in FILES:
                if (work/name).is_file():
                    shutil.copyfile(work/name,folder/name)
        save(folder/"exit.json",dict(state=state,seconds=elapsed))
        require(state=="OK",state)




def failed_batch(reg):
    folder = ORIGINAL_ROOT / "batch-000"
    require(sorted(p.name for p in ORIGINAL_ROOT.glob("batch-*")) == ["batch-000"],
            "Unexpected original batch reservations")
    require(digest(folder/"partial.json")==PARTIAL_PIN and
            read(folder/"partial.json")=={k:v for k,v in seal(folder).items() if k!="partial.json"},
            "Original failed batch archive changed")
    require(read(folder/"failure.json")==dict(type="KeyError", error="'metrics'"),
            "Different broker failure")
    require(read(folder/"reservation.json")==dict(batch=reg["jobs"][0], inputs=reg["inputs"],
                                                  registration=ORIGINAL_PIN),"Original reservation drift")
    return folder


def continuation_registration():
    original = HERE / "registration.json"
    require(digest(original)==ORIGINAL_PIN and digest(ORIGINAL_ROOT/"registration.json")==ORIGINAL_PIN,
            "Original Stage H registration changed")
    previous = read(original)
    reg = registration()
    require(digest(HERE/"history/broker-v1.py.txt")==previous["hashes"][BROKER_KEY],
            "Original broker snapshot does not match its pin")
    require(reg == {**previous, "hashes":{**previous["hashes"], BROKER_KEY:reg["hashes"][BROKER_KEY]}},
            "Unexpected change outside broker")
    failed_batch(previous)
    return dict(**reg, correction=dict(parent=ORIGINAL_PIN, partial=PARTIAL_PIN, batch=0,
                old_broker=previous["hashes"][BROKER_KEY], new_broker=reg["hashes"][BROKER_KEY],
                validation_time_origin="CPU recovery", reason="Read flat independent-validator metrics"))


def audit_original(reg):
    folder = failed_batch(reg)
    job = reg["jobs"][0]
    prepared = PREP/job["case"]
    result = check(folder, job, prepared, reg)
    with np.load(prepared/"a.npz", allow_pickle=False) as src:
        a = src["matrix"]
    with np.load(prepared/"reference.npz", allow_pickle=False) as ref:
        expected, basis = ref["values"], ref["vectors"]
    norm = read(prepared/"meta.json")["norm"]
    for row in result["rows"]:
        with np.load(folder/(row["id"]+".npz"), allow_pickle=False) as export:
            values, vectors = export["values"], export["vectors"]
        residuals = np.linalg.norm(a@vectors-vectors*values,axis=0)
        independent = dict(residual=max(residuals), eigenvalue=max(abs(np.sort(values)[::-1]-expected)),
                           orthogonality=np.linalg.norm(vectors.T@vectors-np.eye(8),"fro"),
                           backward=max(residuals/((norm+abs(values))*np.linalg.norm(vectors,axis=0))),
                           subspace=max(np.sin(subspace_angles(basis,vectors))))
        for metric, value in independent.items():
            np.testing.assert_allclose(row[metric],value,rtol=1e-7,atol=5e-15)
    return result


def recover(reg, pin):
    require(not ROOT.exists(),"Continuation already exists")
    result = audit_original(reg)
    source = failed_batch(reg)
    with tempfile.TemporaryDirectory(prefix="stage-h-recovery-",dir=ROOT.parent) as temp:
        pending = Path(temp)/ROOT.name
        pending.mkdir()
        folder = pending/"batch-000"
        folder.mkdir()
        for name in FILES+["exit.json"]:
            shutil.copyfile(source/name,folder/name)
            require(digest(folder/name)==read(source/"partial.json")[name],"Recovery copy drift")
        save(folder/"reservation.json",dict(batch=reg["jobs"][0], inputs=reg["inputs"],registration=digest(pin)))
        save(folder/"result.json",result)
        save(folder/"manifest.json",seal(folder))
        reserve(folder)
        shutil.copyfile(pin,pending/"registration.json")
        pending.rename(ROOT)
    print("Recovered four archived calls. 76 GPU calls remain.")


def replay(folder, reservation, data, reg):
    require(read(folder/"reservation.json")==reservation,"Reservation mismatch")
    result = check(folder,reservation["batch"],data,reg)
    saved = read(folder/"result.json")
    for actual, archived in zip(result["rows"], saved["rows"]):
        require(archived["validation_seconds"]>=0 and
                archived["valid_seconds"]==(archived["total_seconds"]+archived["validation_seconds"]
                if archived["valid"] else None),"Archived timing arithmetic")
        actual.update(validation_seconds=archived["validation_seconds"],valid_seconds=archived["valid_seconds"])
        for name in ("residual","eigenvalue","orthogonality","backward","subspace"):
            if actual[name] is not None and archived[name] is not None:
                require(np.isclose(actual[name],archived[name],rtol=1e-7,atol=1e-15),"Metric drift")
                actual[name]=archived[name]
    require(result==saved,"Revalidation drift")
    return saved


def require_recovery(reg, pin):
    folder = ROOT/"batch-000"
    require(digest(ROOT/"registration.json")==digest(pin) and not reserve(folder),
            "CPU recovery not sealed")
    original = read(failed_batch(reg)/"partial.json")
    require(all(digest(folder/name)==original[name] for name in FILES+["exit.json"]),
            "Recovered worker evidence differs from the pinned archive")
    return folder


def run(action):
    pin=HERE/"continuation.json"
    reg=continuation_registration()
    if action=="audit-recovery":
        print(audit_original(reg))
        return
    if action=="register-correction":
        save(pin,reg)
        with (HERE/"continuation.sha256").open("x") as f:
            f.write(digest(pin)+"\n")
        return
    require(read(pin)==reg and digest(pin)==(HERE/"continuation.sha256").read_text().strip(),"Registration drift")
    if action=="recover":
        recover(reg,pin)
        return
    require_recovery(reg,pin)
    if action=="verify-recovery":
        job=reg["jobs"][0]
        saved=replay(ROOT/"batch-000",dict(batch=job,inputs=reg["inputs"],registration=digest(pin)),
                     PREP/job["case"],reg)
        print("Four recovered receipts verified,",sum(r["valid"] for r in saved["rows"]),"valid.")
        return
    if action in ("plan","check-registration"):
        complete = sum(not reserve(folder) for folder in ROOT.glob("batch-*"))
        print(digest(pin),4*complete,"/80 sealed,",80-4*complete,"calls remaining. Full order in",pin)
        return
    if action=="pause":
        (ROOT/"PAUSE").touch(exist_ok=True)
        return
    if action not in ("resume","verify"):
        raise ValueError(action)
    live=action!="verify"
    if live:
        require(os.getenv("LOBPCG_RUNTIME_SHA256")==PIN and os.getenv("LOBPCG_RESEARCH_PIPE"),"Protected session")
    with lock(ROOT/"campaign.lock"):
        if action=="resume" and (ROOT/"PAUSE").exists():
            (ROOT/"PAUSE").rename(ROOT/f"pause-{time.time_ns()}")
        records=[]
        session=time.monotonic()
        durations=[]
        for i,b in enumerate(reg["jobs"]):
            folder=ROOT/f"batch-{i:03}"
            fresh=reserve(folder)
            if fresh:
                require(live,"Incomplete registration")
                if (ROOT/"PAUSE").exists():
                    print("Paused at",4*i,"/80")
                    return
                require(shutil.disk_usage(ROOT).free>=5*G and free_host_bytes()>=8*G,"Host preflight")
            print(f"{4*i}/80",b,"prepare" if fresh else "verify")
            data=PREP/b["case"]
            reservation=dict(batch=b, inputs=reg["inputs"], registration=digest(pin))
            if fresh:
                require(continuation_registration()==reg,"Source changed")
                if (ROOT/"PAUSE").exists():
                    print("Paused before reservation",i)
                    return
                folder.mkdir()
                save(folder/"reservation.json",reservation)
                start=time.monotonic()
                try:
                    collect(folder,b,data,reg)
                    require(continuation_registration()==reg,"Source changed")
                    result=check(folder,b,data,reg)
                    save(folder/"result.json",result)
                    save(folder/"manifest.json",seal(folder))
                    reserve(folder)
                except BaseException as err:
                    save(folder/"failure.json",dict(error=str(err),type=type(err).__name__))
                    save(folder/"partial.json",seal(folder))
                    raise
                durations.append(time.monotonic()-start)
            else:
                result=replay(folder,reservation,data,reg)
            records.append(result)
            for j,r in enumerate(result["rows"]):
                print(4*i+j+1,"/80",r["id"],r["reason"] or "VALID","steps",r["steps_mixed"],"+",r["steps64"],
                      "checks",r["checks"],"solver s",r["solver_seconds"],"valid s",r["valid_seconds"])
            if durations:
                print(80-4*(i+1),"remaining, elapsed",round(time.monotonic()-session),
                      "s, ETA",round(np.mean(durations)*(19-i)),"s")
        decision=summarize(records)
        dest=ROOT/"qualification.json"
        if live and not dest.exists():
            save(dest,decision)
        require(read(dest)==decision,"Summary mismatch")
        print(decision)
        print("Stage H complete. 80 calls. No follow-on launch.")


if __name__=="__main__":
    run(sys.argv[1])
