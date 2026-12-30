"""Protected Stage I calibration. The instrumented warmup is excluded from timing."""
from pathlib import Path
from statistics import mean
import os
import shutil
import sys
import tempfile
import threading
import time

from phase3_transfer import broker as h

HERE = Path(__file__).resolve().parent
ORIGINAL_ROOT = h.gap.PRIVATE/"phase3-stage-i-v1"
ROOT = h.gap.PRIVATE/"phase3-stage-i-v2"
ORIGINAL_PIN = "8b36628813126ec856f30180c8a02b17012f3e5011660f28e2f552c66fa90ffb"
FAILED_PIN = "f00d916cb0cd8b70900bff599a30c8e9306f8de5c7cde42bdefc444387fab2e6"
BROKER_KEY = str(Path("phase3_calibrate")/"broker.py")
CASES = ("fashion2048","fashion8192","grid48x60","thermal1")
SAMPLES = ("matrix_cast","product64","product32","product32_with_casts",
           "norms","monitor_device","monitor_host","idle_sync","qr_rank")
FILES = h.FILES + ["calibration.json","exit.json","reservation.json","result.json"]
BUDGET = 300


def schedule():
    jobs = []
    for i,case in enumerate(CASES):
        n,largest,is_sparse=h.CASES[case]
        order=("M0","F25") if i%2==0 else ("F25","M0")
        jobs.extend(dict(case=case,n=n,largest=largest,sparse=is_sparse,mode=mode) for mode in order)
    return jobs


def payload(mode):
    if mode not in ("M0","F25"):
        raise ValueError("Unregistered mode")
    content = h.staged(mode)+(HERE/"probes.py").read_bytes()+f"\nlobpcg = instrument(lobpcg, {mode!r})\n".encode()
    compile(content,"solver.py","exec")
    return content


def registration():
    from hashlib import sha256
    parent=h.continuation_registration()
    pin=h.HERE/"continuation.json"
    h.require(parent==h.read(pin) and h.digest(pin)==(h.HERE/"continuation.sha256").read_text().strip(),"Stage H pin")
    h.require_recovery(parent,pin)
    batches=sorted(h.ROOT.glob("batch-*"))
    h.require([p.name for p in batches]==[f"batch-{i:03}" for i in range(20)],"Stage H incomplete")
    h.require(all(not h.reserve(p) for p in batches),"Stage H incomplete")
    sources={str(p.relative_to(h.REPO)):h.digest(p) for p in
             [*HERE.glob("*.py"),HERE/"Start.ps1",h.REPO/"STAGE_I_CALIBRATION_PROTOCOL.md"]}
    return dict(parent=h.digest(pin),stage_h_summary=h.digest(h.ROOT/"qualification.json"),
                stage_h_manifests=[h.digest(p/"manifest.json") for p in batches],inputs=parent["inputs"],
                runtime=h.PIN,validators=parent["validators"],limits=h.LIMITS,jobs=schedule(),
                payloads={mode:sha256(payload(mode)).hexdigest() for mode in ("M0","F25")},sources=sources,
                calls=["diagnostic-warmup","measured","measured","measured"],worker_seconds=BUDGET)


def require_manifest(folder):
    if not folder.exists():
        return False
    h.require((folder/"manifest.json").is_file() and h.read(folder/"manifest.json")==h.seal(folder)
              and set(h.seal(folder))==set(FILES),"Interrupted or changed batch. Preserve and reconcile.")
    return True


def continuation_registration():
    original = HERE/"registration.json"
    private = ORIGINAL_ROOT/"registration.json"
    h.require(h.digest(original)==h.digest(private)==ORIGINAL_PIN, "Original Stage I registration drift")
    previous = h.read(original)
    current = registration()
    old_broker = previous["sources"][BROKER_KEY]
    h.require(h.digest(HERE/"history/broker-v1.py.txt")==old_broker, "Original broker snapshot drift")
    h.require(current=={**previous,"sources":{**previous["sources"],BROKER_KEY:current["sources"][BROKER_KEY]}},
              "Stage I change outside the broker")
    failed = ORIGINAL_ROOT/"batch-000"
    h.require(sorted(p.name for p in ORIGINAL_ROOT.glob("batch-*"))==["batch-000"], "Unexpected original reservations")
    partial = failed/"partial.json"
    h.require(h.digest(partial)==FAILED_PIN and
              h.read(partial)=={k:v for k,v in h.seal(failed).items() if k!="partial.json"},
              "Original launch failure evidence drift")
    h.require(h.read(failed/"reservation.json")==dict(batch=current["jobs"][0],
              inputs=current["inputs"],registration=ORIGINAL_PIN), "Original reservation drift")
    task=h.task(current["jobs"][0],h.read(h.PREP/current["jobs"][0]["case"]/"meta.json"))
    h.require(h.read(failed/"exit.json")==dict(state="WORKER_ERROR",seconds=0)
              and h.read(failed/"worker.json")==task
              and h.read(failed/"integrity.json")==dict(runtime_before=h.PIN,runtime_after=h.PIN,
                                                       validator_sha256=current["validators"])
              and not set(h.FILES).intersection(h.seal(failed)).difference(
                  {"worker.json","integrity.json","stdout.txt","stderr.txt"}),
              "Recorded attempt is not the registered pre-release failure")
    return dict(**current,continuation=dict(parent=ORIGINAL_PIN,original_batch=0,partial=FAILED_PIN,
                 startup_state="WORKER_ERROR before GO",completed_calls=0,old_broker=old_broker,
                 new_broker=current["sources"][BROKER_KEY]))


def active_registration():
    pin=HERE/"continuation.json"
    reg=continuation_registration()
    h.require(h.read(pin)==reg and h.digest(pin)==(HERE/"continuation.sha256").read_text().strip(),
              "Stage I continuation registration drift")
    return reg,pin


def initialize_locked(root,pin,live):
    private=root/"registration.json"
    if not private.exists():
        h.require(live and {p.name for p in root.iterdir()}<={"campaign.lock"},
                  "Missing private registration in a directory with existing evidence")
        # Copy exclusively. A failed copy leaves evidence and will fail hash verification.
        with private.open("xb") as stream:
            stream.write(pin.read_bytes())
    h.require(h.digest(private)==h.digest(pin),"Private pin mismatch")


def sealed_prefix(root,jobs):
    names=sorted(p.name for p in root.glob("batch-*"))
    h.require(names==[f"batch-{i:03}" for i in range(len(names))] and len(names)<=len(jobs),
              "Unexpected or noncontiguous batch directories")
    for name in names:
        require_manifest(root/name)
    return len(names)


def collect(folder,job,data,reg):
    with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as temp:
        work=Path(temp)
        for name in ("a.npz","x.npy"):
            shutil.copyfile(data/name,work/name)
        (work/"solver.py").write_bytes(payload(job["mode"]))
        h.require(h.digest(work/"solver.py")==reg["payloads"][job["mode"]],"Payload drift")
        h.save(work/"worker.json",h.task(job,h.read(data/"meta.json")))
        started=time.monotonic()
        done=threading.Event()
        def heartbeat():
            while not done.wait(10):
                receipt=work/"worker-rows.jsonl"
                count=len(receipt.read_bytes().splitlines()) if receipt.is_file() else 0
                print(job["case"],job["mode"],"receipts",count,"/4",round(time.monotonic()-started),"s",flush=True)
        pulse=threading.Thread(target=heartbeat,daemon=True)
        pulse.start()
        try:
            state,elapsed=h.restricted.run(work,"local",BUDGET,ROOT/"STOP")
        finally:
            done.set()
            pulse.join()
            for name in h.FILES+["calibration.json"]:
                if (work/name).is_file():
                    shutil.copyfile(work/name,folder/name)
        h.save(folder/"exit.json",dict(state=state,seconds=elapsed))
        h.require(state=="OK",state)


def check_calibration(folder,job):
    from math import isfinite
    doc=h.read(folder/"calibration.json")
    h.require((doc["mode"],doc["n"],doc["layout"])==
              (job["mode"],job["n"],"torch.sparse_coo" if job["sparse"] else "torch.strided"),"Probe identity")
    trace=doc["trace"]
    steps=[point["step"] for point in trace]
    h.require(steps==sorted(set(steps)) and set(steps)<=set((5,10,17,25)),"Probe step identity")
    for row in trace:
        for name in ("ritz","working","accurate"):
            h.require(len(row[name])==8 and all(isfinite(x) for x in row[name]),"Invalid probe residual")
    micro=doc["microbench"]
    if job["mode"]=="M0":
        h.require(micro is None,"Unexpected M0 microbenchmark")
        return
    h.require(micro["peak_reserved"]>=micro["peak_allocated"]>=micro["allocated_with_low"]>=micro["allocated_before"]>0,
              "Allocation probe")
    expected={(name,w) for name in SAMPLES for w in (
        (8,13,39) if name.startswith("product") else
        (8,) if name in ("norms","monitor_device","monitor_host") else
        (13,) if name=="qr_rank" else (0,))}
    rows=micro["rows"]
    h.require(len(rows)==len(expected) and {(r["operation"],r["width"]) for r in rows}==expected,"Probe coverage")
    for row in rows:
        h.require(len(row["samples"])==3 and all(isfinite(r["wall_seconds"]) and isfinite(r["stream_seconds"])
                  and r["wall_seconds"]>0 and r["stream_seconds"]>=0 for r in row["samples"]),"Bad microbenchmark timing")


def run(action):
    if action=="register-continuation":
        pin=HERE/"continuation.json"
        with h.lock(ORIGINAL_ROOT/"campaign.lock"):
            h.save(pin,continuation_registration())
        with (HERE/"continuation.sha256").open("x",encoding="ascii") as stream:
            stream.write(h.digest(pin)+"\n")
        return
    reg,pin=active_registration()
    if action in ("plan","check-registration"):
        sealed=0
        if ROOT.exists():
            private=ROOT/"registration.json"
            h.require((private.is_file() and h.digest(private)==h.digest(pin)) or
                      (not private.exists() and {p.name for p in ROOT.iterdir()}<={"campaign.lock"}),
                      "Private initialization or registration drift")
            sealed=sealed_prefix(ROOT,reg["jobs"])
        print(h.digest(pin),f"{4*sealed}/32 calls sealed, {32-4*sealed} remaining in {ROOT}")
        return
    if action=="pause":
        h.require(h.digest(ROOT/"registration.json")==h.digest(pin),"Private pin mismatch")
        (ROOT/"PAUSE").touch()
        return
    h.require(action in ("start","resume","verify"),"Unknown action")
    live=action!="verify"
    if live:
        h.require(os.getenv("LOBPCG_RUNTIME_SHA256")==h.PIN and os.getenv("LOBPCG_RESEARCH_PIPE"),"Protected session")
        ROOT.mkdir(exist_ok=True)
    else:
        h.require((ROOT/"registration.json").is_file(),"Private campaign has not been initialized")
    with h.lock(ROOT/"campaign.lock"):
        initialize_locked(ROOT,pin,live)
        sealed_prefix(ROOT,reg["jobs"])
        if action=="resume" and (ROOT/"PAUSE").exists():
            (ROOT/"PAUSE").rename(ROOT/f"pause-{time.time_ns()}")
        durations=[]
        for index,job in enumerate(reg["jobs"]):
            folder=ROOT/f"batch-{index:03}"
            data=h.PREP/job["case"]
            reservation=dict(batch=job,inputs=reg["inputs"],registration=h.digest(pin))
            if require_manifest(folder):
                h.replay(folder,reservation,data,reg)
                check_calibration(folder,job)
                print(4*(index+1),"/32 already sealed",flush=True)
                continue
            h.require(live,"Incomplete Stage I archive")
            if (ROOT/"PAUSE").exists():
                print("Paused",4*index,"/32 sealed")
                return
            h.require(shutil.disk_usage(ROOT).free>=5*h.G and h.free_host_bytes()>=8*h.G,"Host preflight")
            h.require(active_registration()==(reg,pin),"Source drift before reservation")
            folder.mkdir()
            h.save(folder/"reservation.json",reservation)
            start=time.monotonic()
            try:
                collect(folder,job,data,reg)
                h.require(active_registration()==(reg,pin),"Source drift after worker")
                result=h.check(folder,job,data,reg)
                check_calibration(folder,job)
                h.save(folder/"result.json",result)
                h.save(folder/"manifest.json",h.seal(folder))
                require_manifest(folder)
            except BaseException as error:
                h.save(folder/"failure.json",dict(error=str(error),kind=type(error).__name__))
                h.save(folder/"partial.json",h.seal(folder))
                raise
            durations.append(time.monotonic()-start)
            print(4*(index+1),"/32",job["case"],job["mode"],"measured valid",
                  sum(row["valid"] for row in result["rows"][1:]),"/3",
                  "ETA seconds",round(mean(durations)*(7-index)),flush=True)
    print("Stage I archive complete and verified")


if __name__=="__main__":
    run(sys.argv[1])
