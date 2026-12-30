"""Manual Stage J campaign entry. No authenticated or GPU work on import."""
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import threading
import time

import numpy as np

from precision_policy_search import experiment as e
from precision_policy_search.config import parse
from stage_j_execution.controller import develop,slot_record
from stage_j_execution import dispatch, proposal
from stage_j_holdout import profiles
from ai_lobpcg.runtime_integrity import verify as verify_runtime

h=e.stage_i.h
HERE=Path(__file__).resolve().parent
ORIGINAL_ROOT=h.gap.PRIVATE/"phase3-stage-j-v1"
PRIOR_ROOT=h.gap.PRIVATE/"phase3-stage-j-v2"
ROOT=h.gap.PRIVATE/"phase3-stage-j-v3"
ORIGINAL_PIN="f9077a9b3f3da2b8befabbdf51c22b4309e0ed5afdb37b2cbe4cb2338193b80a"
PRIOR_PIN="9e3674b68fd96aff9e50089fcecf06d80a71e2bab173b592c12bf00589e2cd40"
REG=HERE/"dispatch-recovery.json"
PINFILE=HERE/"dispatch-recovery.sha256"
CORRECTED=("Start.ps1","ProposalClient.ps1","live.py","proposal.py")
DISPATCH_CORRECTION=("Start.ps1","live.py","dispatch.py")
FAILED_BATCH="t1-r1-deterministic-fashion8192"
FAILED_BATCH_PIN="f21486b92b771f3d0c78625b844f89f9f06f9905642a19771909f689bacc03a6"
FAILED_CANARY={
    "events.jsonl":"3a4529247c3d8b38c2a6ec7f0089a323afb20df4d9b31d0cbd3bf0928d294bdc",
    "request.json":"d30be1ab01ed4fe86a1475b126a4c46cd6c7a302811c813e1d8f8fd4726ac171",
    "response.json":"e66044732b8ee4ba9265501610aa1c6ea150ba1b1c787f32ce5e6c19cb8c09b7",
    "stderr.txt":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}
REF=dict(family="fp64")
CONTROLS=(("M0",REF),("F17",dict(family="fixed",step=17)),("F25",dict(family="fixed",step=25)))
TRANSPORT="eda77b01d5406bcead1835dbe4f0eba623bfe7394127a005cfb2c47439af0118"
AGENT_TOOL_HASHES={
    "codex-0.172.0/bin/codex.exe":"3f42b12274b353ecb3ec555e6c8d0a43f6c6cb29c3a546179bc12dee4855deb6",
    "python3106/python.exe":"32ce1d2650ea8b9d394f5b8f94677d27888dccdc3713365bf903a8c465c9d776",
}


def registration():
    readiness=profiles.readiness()
    h.require(h.read(profiles.RECEIPT)==readiness,"Stage J readiness changed")
    h.require(h.digest(h.REPO/"ai_lobpcg/Start-ResearchSession.ps1")==TRANSPORT,"Transport drift")
    sources=[*HERE.glob("*.py"),*HERE.glob("*.ps1"),h.REPO/"STAGE_J_LIVE_PROTOCOL_ADDENDUM.md"]
    current=dict(readiness=h.digest(profiles.RECEIPT),design=h.digest(e.DESIGN),
                holdout=readiness["holdout_commitment"],runtime=h.PIN,
                validators=e.stage_i.active_registration()[0]["validators"],
                limits=h.LIMITS,costs=readiness["calibration"],queue=readiness["deterministic"],
                slots=len(e.schedule()),maximum_calls=420,agent_model=proposal.MODEL,
                agent_effort=proposal.EFFORT,timeout=proposal.TIMEOUT,agent_tools=AGENT_TOOL_HASHES,
                sources={str(f.relative_to(h.REPO)):h.digest(f) for f in sources})
    original=HERE/"registration.json"
    h.require(h.digest(original)==h.digest(ORIGINAL_ROOT/"registration.json")==ORIGINAL_PIN,
              "Original Stage J launch pin changed")
    saved=h.read(original)
    changed={}
    for name in CORRECTED:
        key=str((HERE/name).relative_to(h.REPO))
        h.require(h.digest(HERE/"history"/(name+".v1.txt"))==saved["sources"][key],"Original source snapshot changed")
        changed[key]=current["sources"][key]
    prior_pin=HERE/"recovery.json"
    h.require(h.digest(prior_pin)==h.digest(PRIOR_ROOT/"registration.json")==PRIOR_PIN,"Stage J v2 pin drift")
    prior=h.read(prior_pin)
    previous_hashes={}
    for name in DISPATCH_CORRECTION:
        key=str((HERE/name).relative_to(h.REPO))
        sha=prior["sources"][key]
        h.require(h.digest(HERE/"history"/(name+".v2.txt"))==sha,"Stage J v2 source snapshot changed")
        previous_hashes[key]=sha
    previous_core={**current,"sources":{**current["sources"],**previous_hashes}}
    previous_changes={key:previous_core["sources"][key] for key in changed}
    h.require(previous_core=={**saved,"sources":{**saved["sources"],**previous_changes}},
              "Stage J changes outside approved transport scope")
    h.require(not (ORIGINAL_ROOT/"development").exists() and not any((ORIGINAL_ROOT/"evaluations").iterdir())
              and not any((ORIGINAL_ROOT/"proposals").iterdir()),"Unexpected original campaign spending")
    previous=ORIGINAL_ROOT/"canaries/canary-runtime_only"
    h.require(h.seal(previous)==FAILED_CANARY,"Original failed canary evidence changed")
    archived=h.read(previous/"response.json")
    h.require(archived["outcome"]==0 and parse(archived["answer"])==REF and
              proposal.extract((previous/"events.jsonl").read_text(encoding="utf-8"))==archived["answer"],
              "Original agent success evidence changed")
    original_recovery=dict(parent=ORIGINAL_PIN,failed_canary=FAILED_CANARY,
                amendment=h.digest(h.REPO/"STAGE_J_PROPOSAL_TRANSPORT_RECOVERY.md"),
                spent_proposal_slots=0,spent_gpu_calls=0)
    h.require(prior=={**previous_core,"recovery":original_recovery},"Unapproved Stage J dispatch changes")
    return dict(**current,recovery=original_recovery,dispatch_recovery=previous_evidence(prior))


def previous_evidence(reg):
    batches={f"reference-{t}-{case}" for t in e.TRAJECTORIES for case in e.DEVELOPMENT}
    evaluations=PRIOR_ROOT/"evaluations"
    h.require({p.name for p in evaluations.iterdir()}==batches|{FAILED_BATCH},"Unexpected Stage J v2 evaluations")
    references={}
    for name in sorted(batches):
        folder=evaluations/name
        h.require(h.read(folder/"manifest.json")==h.seal(folder) and set(h.seal(folder))==set(dispatch.FILES),
                  "Prior M0 manifest differs")
        references[name]=h.digest(folder/"manifest.json")
    failed=evaluations/FAILED_BATCH
    h.require(h.digest(failed/"partial.json")==FAILED_BATCH_PIN and
              h.read(failed/"partial.json")=={k:v for k,v in h.seal(failed).items() if k!="partial.json"},
              "Failed F17 batch evidence differs")
    receipt=h.read(failed/"reservation.json")
    prepared=PRIOR_ROOT/"inputs/t1-fashion8192"
    h.require(receipt["registration"]==PRIOR_PIN and receipt["policy"]==dict(family="fixed",step=17)
              and receipt["batch"]==dict(case="fashion8192",n=8192,largest=True,sparse=False,mode="F17")
              and receipt["inputs"]=={n:h.digest(prepared/n) for n in ("a.npz","x.npy","reference.npz","meta.json")}
              and h.read(failed/"worker.json")==h.task(receipt["batch"],h.read(prepared/"meta.json"))
              and h.read(failed/"exit.json")["state"]=="WORKER_ERROR"
              and h.read(failed/"integrity.json")==dict(runtime_before=h.PIN,runtime_after=h.PIN,
                                                       validator_sha256=reg["validators"])
              and dispatch.worker_diagnostic(failed/"stderr.txt").get("undefined_name")=="np"
              and not (failed/"worker-rows.jsonl").exists() and not list(failed.glob("call-*.npz")),
              "Failure was not the registered pre-solve import error")
    original_slot=PRIOR_ROOT/"development/t1-r1-deterministic"
    h.require({p.name for p in original_slot.iterdir()}=={"reservation.json","proposal.json"} and
              h.read(original_slot/"reservation.json")==e.schedule()[0] and
              parse(h.read(original_slot/"proposal.json")["raw"])==reg["queue"]["1"][0]==receipt["policy"] and
              not any((PRIOR_ROOT/"proposals").iterdir()),"Unexpected original slot state")
    canaries=PRIOR_ROOT/"canaries"
    for role,account in (("runtime_only","LobAgentA"),("correctness_aware","LobAgentB")):
        h.require(parse(canary_receipt(canaries/f"canary-{role}",account))==REF,"Prior authentication receipt")
    return dict(parent=PRIOR_PIN,reference_manifests=references,completed_gpu_calls=24,
                failed_candidate_calls=0,partial=FAILED_BATCH_PIN,policy=receipt["policy"],slot=e.schedule()[0],
                proposal_files=h.seal(original_slot),auth_canaries={
                    f"canary-{arm}":h.seal(canaries/f"canary-{arm}")
                    for arm in ("runtime_only","correctness_aware")},
                cpu_canary=h.digest(canaries/"protected-cpu/manifest.json"),
                amendment=h.digest(h.REPO/"STAGE_J_DISPATCH_RECOVERY.md"))


def committed():
    reg=registration()
    from stage_j_reconcile import state
    h.require(h.digest(REG)==PINFILE.read_text().strip(),"Stage J launch registration mismatch")
    return {**reg,"pin":h.digest(REG),"interruption":state.check(reg)}


def archive_inputs(dest,prepared,seed,n,verify):
    pin={name:h.digest(prepared/name) for name in ("a.npz","reference.npz","meta.json")}
    required=set(pin)|{"x.npy","manifest.json"}
    if dest.exists():
        manifest=h.read(dest/"manifest.json")
        h.require(set(p.name for p in dest.iterdir())==required and manifest==
                  {f:h.digest(dest/f) for f in required-{"manifest.json"}} and
                  all(manifest[k]==v for k,v in pin.items()),"Development input drift")
        h.require(np.array_equal(np.load(dest/"x.npy",allow_pickle=False),
                                 np.random.default_rng(seed).standard_normal((n,13))),"Development start drift")
        return
    h.require(not verify,"Missing development input")
    dest.mkdir()
    for name in pin:
        shutil.copyfile(prepared/name,dest/name)
    np.save(dest/"x.npy",np.random.default_rng(seed).standard_normal((n,13)))
    h.save(dest/"manifest.json",{name:h.digest(dest/name) for name in required-{"manifest.json"}})


def holdout_inputs(root,reg,nominations,closed,verify):
    e.released_holdout(e.HOLDOUT,reg["holdout"],nominations,closed)
    meta=h.read(e.HOLDOUT/"seal.json")
    h.require(meta["design"]==reg["design"] and len(meta["cases"])==3,"Holdout design")
    result=[]
    for case in meta["cases"]:
        name=f"fixture-{case['id']}"
        out=root/name
        with np.load(e.HOLDOUT/case["file"],allow_pickle=False) as data:
            if not out.exists():
                h.require(not verify,"Missing prepared holdout")
                out.mkdir()
                if case["sparse"]:
                    np.savez(out/"a.npz",indices=data["indices"],data=data["data"])
                else:
                    np.savez(out/"a.npz",matrix=data["matrix"])
                np.save(out/"x.npy",data["initial"])
                np.savez(out/"reference.npz",values=data["values"],vectors=data["basis"])
                h.save(out/"meta.json",{key:case[key] for key in ("norm","tol")})
                h.save(out/"manifest.json",h.seal(out))
            h.require(h.read(out/"manifest.json")==h.seal(out) and
                      h.read(out/"meta.json")=={key:case[key] for key in ("norm","tol")},"Holdout staging manifest")
            for filename,fields in (("a.npz",("indices","data") if case["sparse"] else ("matrix",)),
                                    ("reference.npz",("values","vectors"))):
                with np.load(out/filename,allow_pickle=False) as copy:
                    h.require(all(np.array_equal(copy[k],data[k]) for k in fields),"Holdout staging bytes")
            h.require(np.array_equal(np.load(out/"x.npy",allow_pickle=False),data["initial"]),"Holdout initial block")
        result.append((dict(case=name,n=case["n"],largest=case["largest"],sparse=case["sparse"]),out))
    return result


def canary_receipt(inbox, account, process_code=None):
    transport=h.read(inbox/"transport.json") if (inbox/"transport.json").exists() else {}
    if transport.get("status")!="process_exited":
        raise ValueError(transport.get("status","transport_receipt_missing"))
    if (transport.get("protocol")!="stage-j-proposal-v2" or transport.get("account")!=account or
            not isinstance(transport.get("request_id"),str) or
            re.fullmatch("[0-9a-f]{32}",transport["request_id"]) is None or
            type(transport.get("exit_code")) is not int or
            (process_code is not None and transport["exit_code"]!=process_code)):
        raise ValueError("malformed_transport_receipt")
    auth=h.read(inbox/"agent-status.json") if (inbox/"agent-status.json").exists() else {}
    if auth.get("authenticated") is False:
        raise ValueError("authentication_status_failed")
    if not (auth.get("authenticated") is True and auth.get("auth_exit_code")==0
            and auth.get("mcp_empty") is True and auth.get("cli_version")=="0.172.0"):
        raise ValueError("missing_or_unverified_auth_status")
    response=h.read(inbox/"response.json") if (inbox/"response.json").exists() else {}
    if (response.get("model"),response.get("effort"))!=(proposal.MODEL,proposal.EFFORT):
        raise ValueError("malformed_agent_receipt")
    if transport["exit_code"]!=0 or type(response.get("outcome")) is not int or response["outcome"]!=0:
        raise ValueError("agent_outcome_"+str(response.get("outcome","absent")) if
                         response.get("outcome") in (0,"REJECTED","TIMEOUT","AUTH_STATUS_FAILED") else "agent_inference_failed")
    answer=response.get("answer")
    if not isinstance(answer,str) or proposal.extract((inbox/"events.jsonl").read_text(encoding="utf-8"))!=answer:
        raise ValueError("malformed_or_untrusted_agent_answer")
    return answer


def submit(root,job,history,reg,canary=False):
    identifier=("canary-"+job["arm"] if canary else
                f"t{job['trajectory']}-r{job['round']}-{job['arm']}")
    inbox=root/identifier
    if canary and inbox.exists():
        index=next(i for i in range(2,1000) if not (root/f"{identifier}-{i:03}").exists())
        inbox=root/f"{identifier}-{index:03}"
    inbox.mkdir()
    request=dict(menu=h.read(e.DESIGN)["policy_space"],calibration=reg["costs"],history=history,canary=canary)
    h.save(inbox/"request.json",request)
    account="LobAgentA" if job["arm"]=="runtime_only" else "LobAgentB"
    try:
        result=subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","RemoteSigned",
                         "-File",str(HERE/"ProposalClient.ps1"),"-Account",account,"-Inbox",str(inbox)],
                        timeout=1000,check=False)
    except (subprocess.TimeoutExpired,OSError) as error:
        h.save(inbox/"broker-status.json",dict(account=account,status="proposal_client_failed",
                                               reason=type(error).__name__))
        if canary:
            raise ValueError(f"Stage J proposal client failed for {account}; see private diagnostics") from None
        return ""
    try:
        answer=canary_receipt(inbox,account,result.returncode)
        if canary and parse(answer)!=REF:
            raise ValueError("canary_answer_incorrect")
    except (ValueError,KeyError,OSError) as error:
        # Keep status codes in the researcher ledger. Do not return diagnostics to the agent.
        h.save(inbox/"broker-status.json",dict(account=account,status="receipt_rejected",
                                               reason=str(error) if str(error).replace("_","").isalnum()
                                               else type(error).__name__))
        print(f"Stage J proposal receipt rejected for {account}: {h.read(inbox/'broker-status.json')['reason']}",flush=True)
        if canary:
            raise ValueError(f"Stage J authenticated canary failed for {account}; see private diagnostics") from None
        return ""
    h.save(inbox/"broker-status.json",dict(account=account,status="verified"))
    return answer


def authenticate(canaries,reg,roles=("runtime_only","correctness_aware")):
    canaries.mkdir(exist_ok=True)
    for arm,account in (("runtime_only","LobAgentA"),("correctness_aware","LobAgentB")):
        if arm not in roles:
            continue
        passed=False
        for path in sorted(canaries.glob(f"canary-{arm}*")):
            try:
                if parse(canary_receipt(path,account))==REF:
                    passed=True
                    break
            except (ValueError,KeyError,OSError):
                continue
        if not passed:
            submit(canaries,dict(arm=arm),[],reg,canary=True)
        print(f"Stage J authentication and trusted receipt verified for {account}",flush=True)


def preflight():
    reg=committed()
    h.require(reg["limits"]==h.LIMITS,"Accuracy settings")
    print("Stage J checks registered inputs and the protected runtime.",flush=True)
    verify_runtime(h.gap.PRIVATE.parent/"runtime-v2",h.PIN)
    for account in ("LobAgentA","LobAgentB"):
        root=h.gap.PRIVATE.parent/account
        for name,sha in reg["agent_tools"].items():
            h.require(h.digest(root/name)==sha,"Stage J agent tool identity")
        home=root/"codex-home"
        h.require((home/"auth.json").is_file() and not (home/"config.toml").exists(),"Dedicated authentication home")
    print(reg["pin"],"24 slots, at most 420 calls. Protected session authentication canaries precede development.",
          flush=True)
    return reg


def replay_references(reg, *, independent=False):
    """Replay the six sealed reference batches under their original dispatch pin."""
    archived_reg={**reg,"pin":PRIOR_PIN}
    for t,seed in zip(e.TRAJECTORIES,h.read(e.DESIGN)["development_seeds"]):
        for case in e.DEVELOPMENT:
            n,largest,sparse=h.CASES[case]
            path=PRIOR_ROOT/"inputs"/f"t{t}-{case}"
            archive_inputs(path,h.PREP/case,seed,n,True)
            job=dict(case=case,n=n,largest=largest,sparse=sparse)
            name=f"reference-{t}-{case}"
            folder=PRIOR_ROOT/"evaluations"/name
            h.require(h.digest(folder/"manifest.json")==reg["dispatch_recovery"]["reference_manifests"][name],
                      "Reference manifest commitment changed")
            rows=dispatch.batch(folder,job,path,REF,None,archived_reg,verify=True)
            original=h.read(folder/"result.json")
            h.require(all(row["valid"] for row in original["rows"]) and len(original["rows"])==4,"Archived M0 failed")
            if independent:
                from stage_h_results.audit import independent as recompute
                recompute(folder,job,path,original)
            yield t,case,path,rows


def seed_reserved_slot(reg,references,verify):
    prior_root=PRIOR_ROOT/"development"
    current=ROOT/"development"
    expected=dict(design_commitment=PRIOR_PIN,schedule=e.schedule(),references=references,
                  deterministic=reg["queue"])
    h.require(h.read(prior_root/"registration.json")==expected,"Prior development registration differs")
    prior=prior_root/"t1-r1-deterministic"
    dest=current/prior.name
    if not dest.exists():
        h.require(not verify and not current.exists(),"Incomplete continuation seed")
        current.mkdir()
        h.save(current/"registration.json",{**expected,"design_commitment":reg["pin"]})
        dest.mkdir()
        for name in ("reservation.json","proposal.json"):
            shutil.copyfile(prior/name,dest/name)
    h.require(all(h.digest(dest/name)==sha for name,sha in reg["dispatch_recovery"]["proposal_files"].items()),
              "Original proposal or reservation changed")


def run(action):
    if action=="register-interruption":
        from stage_j_reconcile.state import register
        register(registration())
        return
    if action=="register":
        with h.lock(ORIGINAL_ROOT/"session.lock"), h.lock(PRIOR_ROOT/"session.lock"):
            h.save(REG,registration())
        with PINFILE.open("x",encoding="ascii") as f:
            f.write(h.digest(REG)+"\n")
        return
    reg=committed()
    if action=="plan":
        preflight()
        return
    if action=="audit-recovery":
        count=0
        for t,case,_,rows in replay_references(reg,independent=True):
            count+=4
            print(t,case,"4/4 valid", "median solver s",median(row["solver_seconds"] for row in rows),
                  "median valid s",median(row["valid_seconds"] for row in rows))
        dispatch.cpu_canary(PRIOR_ROOT/"canaries/protected-cpu",{**reg,"pin":PRIOR_PIN},verify=True)
        print(count,"archived reference calls verified. No GPU executions.")
        return
    if action=="pause":
        h.require(h.digest(ROOT/"registration.json")==reg["pin"],"Private Stage J pin")
        (ROOT/"PAUSE").touch()
        return
    h.require(action in ("start","recover","resume","verify"),"Unknown Stage J action")
    verify=action=="verify"
    if not verify:
        h.require(os.getenv("LOBPCG_RESEARCH_PIPE") and os.getenv("LOBPCG_RUNTIME_SHA256")==h.PIN,"Protected session required")
    if action in ("start","recover","resume"):
        ROOT.mkdir(exist_ok=True)
    with h.lock(ROOT/"session.lock"):
        if not (ROOT/"registration.json").exists():
            h.require(action in ("start","recover","resume") and {p.name for p in ROOT.iterdir()}=={"session.lock"},
                      "Incomplete Stage J initialization")
            with (ROOT/"registration.json").open("xb") as fout:
                fout.write(REG.read_bytes())
        h.require(h.digest(ROOT/"registration.json")==reg["pin"],"Private Stage J pin")
        if action=="recover":
            if "dispatch_recovery" in reg:
                dispatch.cpu_canary(PRIOR_ROOT/"canaries/protected-cpu",{**reg,"pin":PRIOR_PIN},verify=True)
            else:
                authenticate(ROOT/"canaries",reg)
            print("Stage J recovery canaries passed. No proposal slots or GPU calls consumed.",flush=True)
            return
        if action=="resume" and (ROOT/"PAUSE").exists():
            (ROOT/"PAUSE").rename(ROOT/f"pause-{time.time_ns()}")
        run_session(reg,verify)


def run_session(reg,verify):
    continuing="dispatch_recovery" in reg
    interruption=reg.get("interruption")
    folders={name:ROOT/name for name in ("inputs","evaluations","proposals","canaries","final-inputs")}
    for folder in folders.values():
        if not verify:
            folder.mkdir(exist_ok=True)
    inputs={}
    jobs={}
    for t,seed in zip(e.TRAJECTORIES,h.read(e.DESIGN)["development_seeds"]):
        for case in e.DEVELOPMENT:
            n,largest,sparse=h.CASES[case]
            dest=(PRIOR_ROOT/"inputs" if continuing else folders["inputs"])/f"t{t}-{case}"
            if not continuing:
                archive_inputs(dest,h.PREP/case,seed,n,verify)
            inputs[t,case]=dest
            jobs[case]=dict(case=case,n=n,largest=largest,sparse=sparse)
    if continuing:
        dispatch.cpu_canary(PRIOR_ROOT/"canaries/protected-cpu",{**reg,"pin":PRIOR_PIN},verify=True)
        if interruption and not verify:
            authenticate(folders["canaries"],reg,roles=("runtime_only",))
    elif not verify:
        authenticate(folders["canaries"],reg)
    if not continuing:
        dispatch.cpu_canary(folders["canaries"]/"protected-cpu",reg,verify=verify)
    started=time.monotonic()
    status=dict(condition="references",proposals=0,calls=0,unscored=0,live_calls=0,live_seconds=0)
    stop=threading.Event()
    def display():
        elapsed=time.monotonic()-started
        # Keep skipped proposals separate from actual GPU calls. ETA to the planned ceiling.
        calls=status["calls"]
        fresh=status["live_calls"]
        eta="pending" if fresh==0 else f"{max(0,status['live_seconds']*(420-calls)/fresh)/60:.1f} min (remaining GPU batches, upper plan)"
        print(f"[Stage J] {status['proposals']}/24 slots | {calls}/420 GPU calls ({status['unscored']} unscored) | "
              f"{status['condition']} | {elapsed/60:.1f} min elapsed | ETA {eta}",flush=True)
    def heartbeat():
        while not stop.wait(10):
            display()
    pulse=threading.Thread(target=heartbeat,daemon=True)
    pulse.start()
    def paused():
        return not verify and (ROOT/"PAUSE").exists()
    def evaluate(job,path,policy,source,estimate,replay=False):
        if interruption and path.name==interruption["interrupted_batch"]:
            from stage_j_reconcile import state
            reservation=h.read(path/"reservation.json")
            h.require(h.digest(path/"reservation.json")==interruption["startup_evaluations"][path.name]
                      and reservation["policy"]==policy and reservation["batch"]["case"]==job["case"]
                      and set(h.seal(path))=={"reservation.json"},"Interrupted batch preconditions changed")
            status["calls"]+=4
            status["unscored"]+=4
            display()
            return state.unscored_rows()
        fresh=not path.exists()
        start=time.monotonic()
        rows=dispatch.batch(path,job,source,policy,estimate,reg,verify or replay)
        status["calls"]+=4
        if fresh:
            status["live_calls"]+=4
            status["live_seconds"]+=time.monotonic()-start
        display()
        return rows
    try:
        references={str(t):{} for t in e.TRAJECTORIES}
        if continuing:
            for t,case,path,rows in replay_references(reg):
                if paused():
                    return
                inputs[t,case]=path
                references[str(t)][case]=median(row["valid_seconds"] for row in rows)
                status["calls"]+=4
                display()
            seed_reserved_slot(reg,references,verify)
        else:
            for t in e.TRAJECTORIES:
                for case in e.DEVELOPMENT:
                    if paused():
                        return
                    rows=evaluate(jobs[case],folders["evaluations"]/f"reference-{t}-{case}",
                                  REF,inputs[t,case],None)
                    h.require(all(row["valid"] for row in rows),"Development M0 invalid")
                    references[str(t)][case]=median(row["valid_seconds"] for row in rows)
        def propose(job,history):
            status["condition"]=f"{job['arm']} proposal T{job['trajectory']} R{job['round']}"
            display()
            return submit(folders["proposals"],job,history,reg)
        def candidate(job,policy,replay=False):
            status["condition"]=f"{job['arm']} GPU T{job['trajectory']} R{job['round']}"
            return {case:evaluate(jobs[case],folders["evaluations"]/
                     f"t{job['trajectory']}-r{job['round']}-{job['arm']}-{case}",policy,
                     inputs[job["trajectory"],case],dispatch.profile(reg["costs"][case]),replay)
                    for case in e.DEVELOPMENT}
        def update(job,closed):
            status.update(condition=f"{job['arm']} sealed",proposals=closed)
            display()
        frozen=develop(ROOT/"development",reg["pin"],references,reg["queue"],propose,candidate,
                       verify=verify,progress=update,revalidate=lambda j,c: candidate(j,c,True))
        if frozen is None or paused():
            return
        nominations,closed=frozen
        status["condition"]="sealed holdout after nomination"
        holdouts=holdout_inputs(folders["final-inputs"],reg,nominations,closed,verify)
        results=[]
        for job,source in holdouts:
            if paused():
                return
            similar=[(name,fixture) for name,fixture in jobs.items() if fixture["sparse"]==job["sparse"]]
            nearest=min(similar,key=lambda entry:abs(math.log(entry[1]["n"]/job["n"])))[0]
            policies=list(CONTROLS)
            for (t,arm),slot in nominations.items():
                if slot=="M0":
                    config=REF
                else:
                    path=ROOT/"development"/f"t{t}-r{slot}-{arm}"
                    config=slot_record(path,dict(trajectory=t,round=slot,arm=arm))["config"]
                policies.append((f"t{t}-{arm}",config))
            cache={}
            for label,config in policies:
                if paused():
                    return
                key=json.dumps(config,sort_keys=True)
                if key not in cache:
                    cache[key]=(label,evaluate(job,folders["evaluations"]/f"final-{job['case']}-{label}",
                                               config,source,dispatch.profile(reg["costs"][nearest])))
                actual,rows=cache[key]
                results.append(dict(case=job["case"],label=label,source=actual,config=config,rows=rows))
            selected="F17" if job["n"]>=4096 and not job["sparse"] else "M0"
            result=next(r for r in results if r["case"]==job["case"] and r["label"]==selected)
            results.append({**result,"label":"size"})
        summary=ROOT/"final.json"
        if summary.exists():
            h.require(h.read(summary)==results,"Final Stage J summary drift")
        else:
            h.require(not verify,"Missing Stage J final summary")
            h.save(summary,results)
        print("Stage J archive complete and verified",flush=True)
    finally:
        stop.set()
        pulse.join()


if __name__=="__main__":
    run(sys.argv[1])
