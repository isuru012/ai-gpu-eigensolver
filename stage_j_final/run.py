"""Resume only frozen Stage J holdout evaluations; never enter development."""
import json
import math
import os
from pathlib import Path
import sys
import time

from stage_j_final import audit, batches, inputs
from stage_j_execution import dispatch, live
from stage_j_execution.controller import slot_record

e,h = live.e,live.h
HERE = Path(__file__).resolve().parent
PIN = HERE/"registration.json"


def plan(root, holdouts, nominations, reg):
    jobs = {}
    labels = []
    for job, prepared in holdouts:
        compatible = [case for case in e.DEVELOPMENT if h.CASES[case][2]==job["sparse"]]
        nearest = min(compatible,key=lambda case:abs(math.log(h.CASES[case][0]/job["n"])))
        estimate = dispatch.profile(reg["costs"][nearest])
        policies = list(live.CONTROLS)
        for (t,arm),slot in nominations.items():
            if slot=="M0":
                policy = live.REF
            else:
                path = root/"development"/f"t{t}-r{slot}-{arm}"
                policy = slot_record(path,dict(trajectory=t,round=slot,arm=arm))["config"]
            policies.append((f"t{t}-{arm}",policy))
        cache = {}
        for label,policy in policies:
            key = json.dumps(policy,sort_keys=True)
            if key not in cache:
                cache[key] = label
                name = f"final-{job['case']}-{label}"
                jobs[name] = (job,prepared,policy,estimate)
                # Compile every payload before dispatching the first GPU job.
                dispatch.payload(policy,job,estimate)
            labels.append(dict(case=job["case"],label=label,source=cache[key],config=policy))
        selected = "F17" if job["n"]>=4096 and not job["sparse"] else "M0"
        chosen = next(row for row in labels if row["case"]==job["case"] and row["label"]==selected)
        labels.append({**chosen,"label":"size"})
    return jobs,labels


def checkpoint(root, reg, state, jobs):
    nominations, closed, counts, decisions, eval_pins = state
    total = counts["reference"]+counts["development"]+counts["unscored"]
    h.require(total+4*len(jobs)<=420 and len(nominations)==6 and len(closed)==24,"Registered final budget")
    return dict(parent=reg["pin"],holdout=reg["holdout"],runtime=reg["runtime"],limits=reg["limits"],
                freeze=h.digest(root/"development"/"nominations.json"),
                recovered_interruption=reg["interruption"]["scratch_manifest"],
                initial_stage=h.digest(root/"final-inputs"/"fixture-1"/"manifest.json"),
                scored_archive=counts,slot_decisions=decisions,evaluation_pins=eval_pins,
                planned_final_batches=len(jobs),sources={name:h.digest(HERE/name) for name in
                  ("inputs.py","audit.py","batches.py","run.py","Resume-Final.ps1")})


def scan(root,jobs,reg, *, staged):
    pending = {}
    states = {}
    for name,(job,prepared,policy,estimate) in jobs.items():
        folder = root/"evaluations"/name
        if folder.exists() or staged:
            reservation,payload = batches.planned(job,prepared,policy,estimate,reg)
        if not folder.exists():
            states[name] = "READY"
        elif (folder/"manifest.json").exists():
            states[name] = "SEALED"
            batches.replay(folder,reservation,prepared,reg)
        else:
            states[name] = "RECOVERABLE"
            batches.trusted_partial(folder,reservation,prepared,reg)
        if staged:
            pending[name] = (folder,reservation,prepared,payload)
    existing = {p.name for p in (root/"evaluations").glob("final-*")}
    h.require(existing<=set(jobs),"Unexpected final batch or reservation")
    expected = list(jobs)
    h.require(existing==set(expected[:len(existing)]),"Noncontiguous final holdout batches")
    h.require(list(states.values()).count("RECOVERABLE")<=1 and
              ("RECOVERABLE" not in states.values() or states[expected[len(existing)-1]]=="RECOVERABLE"),
              "Unexpected partial final batches")
    return states,pending


def publish(path, content):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="stage-j-report-",dir=path.parent) as temp:
        pending=Path(temp)/path.name
        h.save(pending,content)
        pending.rename(path)


def dispatch_final(root, jobs, labels, reg, action):
    states,specs = scan(root,jobs,reg,staged=True)
    records = {}
    for name,(folder,reservation,prepared,payload) in specs.items():
        if action=="resume" and (root/"PAUSE").exists():
            print("Stage J paused at a batch boundary.",flush=True)
            return
        state=states[name]
        print(f"[Stage J final] {len(records)}/{len(jobs)} batches closed | {name} | {state}",flush=True)
        if state=="SEALED":
            records[name] = batches.replay(folder,reservation,prepared,reg)
        elif action=="verify":
            raise ValueError(f"{name}: holdout batch remains {state}")
        elif state=="RECOVERABLE":
            records[name] = batches.recover(folder,reservation,prepared,reg)
        else:
            records[name] = batches.execute(folder,reservation,prepared,payload,reg,folder/"STOP")
    report = [{**label,"rows":records[f"final-{label['case']}-{label['source']}"]} for label in labels]
    final=root/"final.json"
    if final.exists():
        h.require(h.read(final)==report,"Stage J final summary drift")
    else:
        h.require(action=="resume","Missing final summary")
        publish(final,report)
    terminal = root/"final-manifest.json"
    manifest = dict(registration=reg["pin"],holdout=reg["holdout"],summary=h.digest(final),
                    nominations=h.digest(root/"development"/"nominations.json") if
                      (root/"development"/"nominations.json").is_file() else None,
                    batches={name:h.digest(folder/"manifest.json") for name,(folder,_,_,_) in specs.items()})
    if terminal.exists():
        h.require(h.read(terminal)==manifest,"Final archive manifest drift")
    else:
        h.require(action=="resume","Missing final archive manifest")
        publish(terminal,manifest)
    print(f"Stage J archive verified. {len(report)} holdout rows; {4*len(jobs)} holdout call slots.",flush=True)


def run(action):
    root = live.ROOT
    reg = live.committed()
    def checked():
        state = audit.completed(root,reg)
        nominations,closed,counts,decisions,_ = state
        holdouts = inputs.read_and_stage(root/"final-inputs",e.HOLDOUT,reg,nominations,closed)
        jobs,labels = plan(root,holdouts,nominations,reg)
        states,_ = scan(root,jobs,reg,staged=False)
        current = checkpoint(root,reg,state,jobs)
        print(f"Stage J development verified: {len(closed)} slots; {len(nominations)} nominations; "
              f"{counts}; {decisions}.",flush=True)
        print(f"Holdout preflight: {len(jobs)} unique batches, {4*len(jobs)} calls; "
              f"{list(states.values()).count('SEALED')} sealed batches.",flush=True)
        if action=="register":
            h.require(all(s=="READY" for s in states.values()) and not (root/"final.json").exists(),
                      "Existing final execution; cannot register this recovery checkpoint")
            h.save(PIN,current)
            return
        h.require(h.read(PIN)==current,"Final-only correction registration changed")
        h.require(not ((root/"final.json").exists() or (root/"final-manifest.json").exists())
                  or all(s=="SEALED" for s in states.values()),"Final report exists before batch completion")
        if action=="check":
            return
        if action=="resume":
            h.require(os.getenv("LOBPCG_RESEARCH_PIPE") and os.getenv("LOBPCG_RUNTIME_SHA256")==h.PIN,
                      "Protected researcher session required")
            live.verify_runtime(h.gap.PRIVATE.parent/"runtime-v2",h.PIN)
            h.require(h.restricted.validator_fingerprints(h.REPO)==reg["validators"],"Validator fingerprint drift")
            holdouts = inputs.read_and_stage(root/"final-inputs",e.HOLDOUT,reg,nominations,closed,stage=True)
            jobs,labels = plan(root,holdouts,nominations,reg)
            if (root/"PAUSE").exists():
                (root/"PAUSE").rename(root/f"pause-{time.time_ns()}")
        dispatch_final(root,jobs,labels,reg,action)
    if action=="resume":
        with h.lock(root/"session.lock"):
            checked()
    else:
        checked()


if __name__=="__main__":
    h.require(len(sys.argv)==2 and sys.argv[1] in ("register","check","resume","verify"),"Unknown final action")
    run(sys.argv[1])
