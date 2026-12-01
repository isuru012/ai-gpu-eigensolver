"""Windows alternate-account launcher. Credentials are entered interactively."""
import os
from pathlib import Path
import json
import subprocess
from time import perf_counter, sleep

from ai_lobpcg.runtime_integrity import digest, verify


def validator_fingerprints(repo):
    sources=[repo/"ai_lobpcg"/"broker.py",repo/"gpu_baseline"/"benchmark.json"]
    for directory in ("validation","gpu_application","gpu_autotune","gpu_performance","gpu_convergence"):
        sources.extend((repo/directory).glob("*.py"))
    return {str(p.relative_to(repo)):digest(p) for p in sorted(sources)}


def run(root, entry, budget, stop):
    python=Path(os.environ["LOBPCG_WORKER_PYTHON"]).resolve(strict=True)
    runtime=python.parents[2]
    pin=os.environ.get("LOBPCG_RUNTIME_SHA256")
    if pin is None or python!=runtime/"venv"/"Scripts"/"python.exe":
        raise RuntimeError("A researcher-pinned protected runtime is required")
    harness=runtime/"harness"/"worker.py"
    scripts=Path(__file__).resolve().parent
    before=verify(runtime,pin)
    if digest(harness)!=digest(scripts/"worker.py"):
        raise RuntimeError("Protected harness differs from the approved source")
    validators=validator_fingerprints(scripts.parent)
    try:
        return _run(root,entry,budget,stop,python,harness,scripts)
    finally:
        after=verify(runtime,pin)
        if validator_fingerprints(scripts.parent)!=validators:
            raise RuntimeError("Researcher validator source changed during execution")
        with (root/"integrity.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(runtime_before=before,runtime_after=after,
                           validator_sha256=validators),stream,indent=2)


def _run(root, entry, budget, stop, python, harness, scripts):
    worker=os.environ["LOBPCG_WORKER_ACCOUNT"]
    (root/"expected-account.txt").write_text(worker,encoding="utf-8")
    (root/"WAIT_FOR_GO").touch()
    subprocess.run(["icacls",str(root),"/grant",f"{worker}:(OI)(CI)M"],
                   check=True,stdout=subprocess.DEVNULL)
    argv=["powershell.exe","-NoProfile","-File",str(scripts/"Start-RestrictedWorker.ps1"),
          "-Python",str(python),"-Harness",str(harness),"-Root",str(root),"-Entry",entry,"-Worker",worker]
    proc=subprocess.Popen(argv)
    pidfile=root/"worker.pid"
    start=None
    deadline=perf_counter()+180

    def terminate():
        (root/"STOP").touch()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if pidfile.exists():
                pid=int(pidfile.read_text(encoding="ascii").strip())
                subprocess.run(["taskkill","/PID",str(pid),"/T","/F"],check=True,
                               stdout=subprocess.DEVNULL)
            proc.kill()
            proc.wait()

    try:
        while proc.poll() is None:
            now=perf_counter()
            if start is None and pidfile.exists():
                start=now
                (root/"GO").touch()
            if stop.exists() or (start is None and now>=deadline) or (start is not None and now-start>=budget):
                terminate()
                return ("INTERRUPTED" if stop.exists() else "TIMEOUT"), 0 if start is None else perf_counter()-start
            sleep(.1)
    except KeyboardInterrupt:
        terminate()
        return "INTERRUPTED",0 if start is None else perf_counter()-start
    return ("OK" if proc.returncode==0 else "WORKER_ERROR"),0 if start is None else perf_counter()-start
