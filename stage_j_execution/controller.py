"""Trusted orchestration contract. Providers must be supplied by the protected launcher."""
from itertools import groupby
import json

from precision_policy_search import experiment as e
from precision_policy_search.config import parse

h = e.stage_i.h


def console_feedback(arm, rows):
    packets=e.feedback(arm,rows)
    if arm=="correctness_aware":
        for packet,row in zip(packets,rows):
            packet["numerical"].update({key:row.get(key) for key in
                ("residual_trend","accuracy_margins","switch_diagnostics")})
    return packets


def seal_slot(path):
    h.save(path/"manifest.json",h.seal(path))


def slot_record(path,expected):
    names={"reservation.json","result.json","manifest.json"}
    if (path/"proposal.json").exists():
        names.add("proposal.json")
    if (not path.is_dir() or {p.name for p in path.iterdir()}!=names or
            h.read(path/"manifest.json")!=h.seal(path) or h.read(path/"reservation.json")!=expected):
        raise ValueError("Incomplete or changed Stage J slot. Preserve evidence for reconciliation.")
    return h.read(path/"result.json")


def operating_rows(outcome):
    if set(outcome)!=set(e.DEVELOPMENT):
        raise ValueError("Evaluator omitted a registered development workload")
    public=[]
    for workload,rows in outcome.items():
        if len(rows)!=3:
            raise ValueError("Expected three terminal measured receipts per workload")
        for index,row in enumerate(rows,1):
            fields={**row,"workload":workload,"repeat":index}
            # All arms require independently assessed exports where available.
            if type(row.get("valid")) is not bool:
                raise ValueError("Independent validation decision missing")
            public.append(fields)
    return public


def develop(root, commitment, references, deterministic, propose, evaluate, *, verify=False,
            progress=lambda job,count: None, revalidate=None):
    """Run or resume the developer ledger. Never open holdout files in this function.

    propose receives the arm, slot, and its prior private permissible feedback.
    evaluate receives only a decoded configuration, registered job and slot ID.
    Both return trusted records. Provider exceptions leave the reservation in place.
    """
    root.mkdir(exist_ok=True)
    expected=dict(design_commitment=commitment, schedule=e.schedule(),references=references,
                  deterministic=deterministic)
    with h.lock(root/"campaign.lock"):
        registration=root/"registration.json"
        if registration.exists():
            if h.read(registration)!=expected:
                raise ValueError("Stage J session identity changed")
        else:
            if {p.name for p in root.iterdir()}!={"campaign.lock"}:
                raise ValueError("Existing evidence lacks a registration")
            h.save(registration,expected)
        planned=[f"t{r['trajectory']}-r{r['round']}-{r['arm']}" for r in e.schedule()]
        existing={p.name for p in root.glob("t*-r*-*")}
        if existing != set(planned[:len(existing)]):
            raise ValueError("Noncontiguous or unexpected Stage J slot evidence")
        previous={}
        candidates={(t,a):{} for t in e.TRAJECTORIES for a in e.ARMS}
        seen={(t,a):set() for t in e.TRAJECTORIES for a in e.ARMS}
        closed=[]
        for (trajectory,round_id), jobs in groupby(e.schedule(),key=lambda j:(j["trajectory"],j["round"])):
            if not verify and (root.parent/"PAUSE").exists():
                return None
            released={}
            for job in jobs:
                arm=job["arm"]
                path=root/f"t{trajectory}-r{round_id}-{arm}"
                key=(trajectory,arm)
                if (path/"manifest.json").exists():
                    result=slot_record(path,job)
                    outcome=result["measured"]
                    if outcome and (verify or revalidate is not None):
                        read_batch=revalidate or evaluate
                        if read_batch(job,result["config"])!=outcome:
                            raise ValueError("Independent Stage J replay differs")
                else:
                    if verify:
                        raise ValueError("Unsealed Stage J development slot")
                    if path.exists():
                        if h.read(path/"reservation.json")!=job or (path/"result.json").exists():
                            raise ValueError("Unexpected incomplete slot, preserve evidence")
                        # A reserved inference with no response is never attempted again.
                        raw=h.read(path/"proposal.json")["raw"] if (path/"proposal.json").exists() else ""
                    else:
                        path.mkdir()
                        h.save(path/"reservation.json",job)
                        raw=(json.dumps(deterministic[str(trajectory)][round_id-1]) if arm=="deterministic"
                             else propose(job,previous.get(key,[])))
                        h.save(path/"proposal.json",dict(raw=raw))
                    try:
                        config=parse(raw)
                    except ValueError:
                        config=None
                    canonical=json.dumps(config,sort_keys=True)
                    if config is None or canonical in seen[key]:
                        result=dict(proposal=raw,config=config,status="NOT_RUN",measured={})
                    else:
                        outcome=evaluate(job,config)
                        operating_rows(outcome)
                        result=dict(proposal=raw,config=config,status="RETURNED",measured=outcome)
                    h.save(path/"result.json",result)
                    seal_slot(path)
                if result["config"] is not None:
                    seen[key].add(json.dumps(result["config"],sort_keys=True))
                if result["measured"]:
                    candidates[key][round_id]=result["measured"]
                    released[key]=console_feedback(arm,operating_rows(result["measured"]))
                else:
                    released[key]=[dict(status=result["status"])]
                closed.append((trajectory,round_id,arm))
                progress(job,len(closed))
            # No agent receives peer results or partial round feedback.
            for key, rows in released.items():
                previous.setdefault(key,[]).append(dict(round=round_id,feedback=rows))
        nominations={key:e.nominate(rows,references[str(key[0])]) for key,rows in candidates.items()}
        freeze=root/"nominations.json"
        frozen=dict(slots=[list(slot) for slot in closed],
                    nominees={f"{t}:{a}":slot for (t,a),slot in nominations.items()})
        if freeze.exists():
            if h.read(freeze)!=frozen:
                raise ValueError("Frozen nomination mismatch")
        elif verify:
            raise ValueError("Final nominations not sealed")
        else:
            h.save(freeze,frozen)
        return nominations,closed
