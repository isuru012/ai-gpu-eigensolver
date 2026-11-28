"""Windows alternate-account launcher. Credentials are entered interactively."""
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter, sleep


def run(root, entry, budget, stop):
    worker=os.environ["LOBPCG_WORKER_ACCOUNT"]
    python=Path(os.environ["LOBPCG_WORKER_PYTHON"]).resolve(strict=True)
    scripts=Path(__file__).resolve().parent
    shutil.copyfile(scripts/"worker.py",root/"worker.py")
    (root/"expected-account.txt").write_text(worker,encoding="utf-8")
    (root/"WAIT_FOR_GO").touch()
    subprocess.run(["icacls",str(root),"/grant",f"{worker}:(OI)(CI)M"],
                   check=True,stdout=subprocess.DEVNULL)
    argv=["powershell.exe","-NoProfile","-File",str(scripts/"Start-RestrictedWorker.ps1"),
          "-Python",str(python),"-Root",str(root),"-Entry",entry,"-Worker",worker]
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
