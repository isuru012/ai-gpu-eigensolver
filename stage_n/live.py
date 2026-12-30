"""Trusted Stage N providers and researcher-side offline/readiness entry points."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from time import monotonic

from ai_lobpcg.restricted import validator_fingerprints
from ai_lobpcg.runtime_integrity import verify as verify_runtime
from stage_j_execution import live as j, proposal
from stage_k.common import ROOT, digest, inventory, read, require, save, GIB
from stage_k.lock import lock
from stage_l.design import FROZEN
from stage_l_ablation.cloud_session import unpack
from stage_n import controller, design as d, prepare, worker

PRIVATE=j.h.gap.PRIVATE/"phase3-stage-n-v1"
CASES={r[0]:r for block in d.DEV for r in block}


def spec(root):
    record=read(root/"design.json")
    require(read(root/"commitment.json")==dict(design=digest(root/"design.json"),holdout=record["commitment"]),
            "Stage N commitment changed")
    require((record["schedule"],record["menu"],record["deterministic"])==
            (d.schedule(),list(d.MENU),list(d.deterministic())) and record["sources"]==prepare.sources()
            and record["validators"]==validator_fingerprints(ROOT)
            and (record["model"],record["effort"],record["timeout"])==(proposal.MODEL,proposal.EFFORT,proposal.TIMEOUT)
            and digest(root/"K-local.json")==record["k_local"]==FROZEN["local"],"Stage N registration changed")
    require(set(record["development"])==set(CASES) and set(record["holdout"])=={r[0] for r in d.HOLDOUT},
            "Stage N fixture coverage")
    for name, expected in record["development"].items():
        f=root/"development"/name
        require(digest(f/"manifest.json")==expected and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                "Development integrity")
    require(digest(root/"holdout.tar")==record["commitment"],"Holdout archive identity")
    return record


def heartbeat(stop,label,start):
    while not stop.wait(10):
        print(f"  {label} | {monotonic()-start:.0f}s elapsed",flush=True)


class Session:
    def __init__(self,root,record,private=False):
        self.root,self.spec=root,record
        self.cost=read(root/"K-local.json")
        self.private=private

    def propose(self,slot,job,request):
        require(self.private,"Live proposal provider requires the protected session")
        directory=self.root/"proposals"
        directory.mkdir(exist_ok=True)
        inbox=directory/slot.name
        inbox.mkdir()
        arm=job["arm"]
        account="LobAgentA" if arm=="runtime_only" else "LobAgentB"
        public=dict(workloads=[dict(id=r[0],family=r[1],dimension=__import__("math").prod(r[2]))
                               for r in d.DEV[job["block"]-1]],
                    frozen_costs=self.cost,initial_controls=request["initial"],
                    policy_guide={"M0":"FP64","F8/F17/F25":"fixed warm switch",
                        "K":"frozen adaptive K","R":"frozen workload routing",
                        "M-cadence-margin":"workload routing plus FP64 checkpoint cadence and cost margin percent"},
                    round=job["round"],slots=8)
        save(inbox/"request.json",dict(menu=[{"id":p} for p in d.MENU],calibration=public,
             history=request["history"],canary=False))
        start=monotonic()
        alive=threading.Event()
        pulse=threading.Thread(target=heartbeat,args=(alive,"isolated AI proposal",start),daemon=True)
        pulse.start()
        answer=None
        try:
            call=subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","RemoteSigned",
                   "-File",str(ROOT/"stage_j_execution/ProposalClient.ps1"),"-Account",account,
                   "-Inbox",str(inbox)],timeout=1000,check=False)
            answer=j.canary_receipt(inbox,account,call.returncode)
            status="RECEIVED"
        except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
            auth=inbox/"agent-status.json"
            response=inbox/"response.json"
            outcome=read(response).get("outcome") if response.exists() else None
            status=("AUTHENTICATION_FAILED" if auth.exists() and read(auth).get("authenticated") is False else
                    "INFERENCE_TIMEOUT" if outcome=="TIMEOUT" or isinstance(exc,subprocess.TimeoutExpired) else
                    "MALFORMED_RESPONSE" if outcome=="REJECTED" else "TRANSPORT_OR_INFERENCE_FAILED")
        finally:
            alive.set()
            pulse.join()
        usage=None
        events=inbox/"events.jsonl"
        if events.exists():
            for line in events.read_text(encoding="utf8").splitlines():
                try:
                    event=json.loads(line)
                except ValueError:
                    continue
                if event.get("type")=="turn.completed" and isinstance(event.get("usage"),dict):
                    usage={k:v for k,v in event["usage"].items() if k in
                           ("input_tokens","cached_input_tokens","output_tokens") and type(v) is int}
        evidence=inventory(inbox)
        save(inbox/"manifest.json",evidence)
        return dict(raw=answer,status=status,seconds=monotonic()-start,usage=usage,
                    expenditure=None,evidence=digest(inbox/"manifest.json"))

    def collect(self,folder,fixture,label,fit):
        require(self.private,"Live protected worker unavailable")
        worker.collect(folder,fixture,label,self.cost,fit,self.spec["validators"],self.root/"STOP-WORKER")

    def validate(self,folder,fixture,label,fit,prior=None):
        return worker.evaluate(folder,fixture,label,self.cost,fit,self.spec["validators"],prior)

    def open_holdout(self,freeze):
        require(len(freeze["nominees"])==9 and len(freeze["slots"])==72
                and read(self.root/"nominations.json")==freeze,"Holdout remains sealed")
        import tempfile
        folder=self.root/"holdout"
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                tmp=Path(tmp)
                unpack(self.root/"holdout.tar",tmp,self.spec["commitment"])
                (tmp/"holdout").rename(folder)
        require({x.name for x in folder.iterdir()}==set(self.spec["holdout"]),"Holdout membership changed")
        for name,pin in self.spec["holdout"].items():
            f=folder/name
            require(digest(f/"manifest.json")==pin and read(f/"manifest.json")==inventory(f,("manifest.json",)),
                    "Holdout fixture drift")


def ensure_live(root):
    require(os.name=="nt" and root==PRIVATE.resolve() and os.getenv("LOBPCG_RUNTIME_SHA256")==j.h.PIN
            and bool(os.getenv("LOBPCG_RESEARCH_PIPE")), "Use the protected Stage N PowerShell session")
    verify_runtime(PRIVATE.parent.parent/"runtime-v2",j.h.PIN)
    for account,hashes in ((a,j.AGENT_TOOL_HASHES) for a in ("LobAgentA","LobAgentB")):
        folder=PRIVATE.parent.parent/account
        for path,pin in hashes.items():
            require(digest(folder/path)==pin,"Pinned agent tools changed")
        require((folder/"codex-home").is_dir() and not (folder/"codex-home/config.toml").exists(),
                "Unexpected Codex profile")
    require(j.h.free_host_bytes()>=8*GIB and shutil.disk_usage(root).free>=6*GIB,"Host memory or disk gate")
    p=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=name,memory.free",
                              "--format=csv,noheader,nounits"],text=True).strip()
    name,free=p.split(",")
    require(name.endswith("RTX 3060 Ti") and int(free.strip())*2**20>=3*GIB,"Live device memory gate")


def recover(root,stopped):
    require(stopped,"Confirm the protected process tree and researcher broker have stopped")
    with lock(root/".lock"):
        pending=[p for p in (root/"batches").iterdir() if not (p/"manifest.json").exists()]
        require(len(pending)<=1,"Multiple interrupted batches require individual inspection")
        for folder in pending:
            require(not (folder/"failure.json").exists(),
                    "Broker or integrity exception requires researcher diagnosis before any disposition")
            if (folder/"exit.json").exists():
                print("Trusted exit present. Resume will replay validation.")
                return
            scratch=folder/"scratch.json"
            source=Path(read(scratch)["path"]) if scratch.is_file() else None
            if source is not None and source.exists():
                require(source.name.startswith("lobpcg-worker-") and source.is_dir() and not source.is_symlink(),
                        "Unexpected scratch tree")
                for name in worker.FILES:
                    f=source/name
                    if f.is_file():
                        target=folder/f"recovered-{name}"
                        if target.exists():
                            require(digest(target)==digest(f),"Recovered receipt mismatch")
                        else:
                            shutil.copyfile(f,target)
            rows=[dict(call=i,execution="INTERRUPTED",valid=False,solver_seconds=None,total_seconds=None)
                  for i in range(3)]
            save(folder/"result.json",dict(state="UNSCORED_INTERRUPTED",rows=rows))
            save(folder/"manifest.json",inventory(folder,("manifest.json",)))
            print("Interrupted GPU reservation sealed unscored. No GPU calls were repeated.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","plan","start","resume","pause","recover","verify","checkpoint"))
    p.add_argument("--root",type=Path,default=PRIVATE)
    p.add_argument("--frozen",type=Path,default=ROOT/"stage-l-work/models/frozen-local.json")
    p.add_argument("--worker-stopped",action="store_true")
    args=p.parse_args()
    root=args.root.resolve()
    if args.action=="prepare":
        prepare.prepare(root,args.frozen)
        print("CPU fixtures and sealed holdout prepared; no execution registration.")
        return
    record=spec(root)
    if args.action=="plan":
        print("Three matched blocks; 72 slots including up to 48 AI proposals; 690 GPU calls maximum.")
        print("Commitment:",digest(root/"design.json"))
        return
    if args.action=="pause":
        if not (root/"PAUSE").exists():
            save(root/"PAUSE",dict(reason="Researcher requested batch-boundary pause"))
        return
    if args.action=="checkpoint":
        from uuid import uuid4
        require(root==PRIVATE.resolve(),"Checkpoint destination must inherit private ACL")
        dest=root.parent/(root.name+"-checkpoint-"+uuid4().hex)
        with lock(root/".lock"):
            before=inventory(root,(".lock",))
            shutil.copytree(root,dest,ignore=shutil.ignore_patterns(".lock"))
            require(inventory(dest)==before and inventory(root,(".lock",))==before,"Checkpoint copy differs")
            save(dest/"checkpoint-inventory.json",before)
        print(f"Private verified checkpoint: {dest}")
        return
    if args.action=="recover":
        recover(root,args.worker_stopped)
        return
    verify=args.action=="verify"
    if not verify:
        ensure_live(root)
        if args.action=="start":
            require(not (root/"registration.json").exists(),"Existing campaign: use Resume")
        if args.action=="resume":
            require((root/"registration.json").is_file(),"No existing campaign to resume")
            if (root/"PAUSE").exists():
                from uuid import uuid4
                (root/"PAUSE").rename(root/f"pause-{uuid4().hex}.json")
    try:
        summary=controller.execute(Session(root,record,not verify),verify)
    except InterruptedError:
        print("Paused at a safe boundary. Resume the same workspace.")
        return
    print(f"{summary['closed_slots']}/72 proposal slots; {summary['reserved_gpu_slots']}/690 GPU slots reserved.")


if __name__=="__main__":
    main()


