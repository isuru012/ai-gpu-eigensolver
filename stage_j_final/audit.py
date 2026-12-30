"""Read-only replay of the completed development campaign."""
from collections import Counter
import csv
import numpy as np
from gpu_application.fixtures import validate
from statistics import median

from stage_h_results.audit import independent
from stage_j_execution import dispatch, live
from stage_j_execution.controller import operating_rows, slot_record
from stage_j_reconcile.state import EVIDENCE, unscored_rows

e, h = live.e, live.h


def unscored_evidence(source, reservation, count):
    """Recheck numerical exports without synthesizing the absent trusted receipts."""
    h.require(h.read(EVIDENCE/"reservation.json")==reservation,"Unscored evidence reservation drift")
    h.require(all(h.digest(source/name)==pin for name,pin in reservation["inputs"].items()),
              "Unscored reference input drift")
    with np.load(source/"a.npz",allow_pickle=False) as operator:
        a=operator["matrix"]
    with np.load(source/"reference.npz",allow_pickle=False) as ref:
        values,basis=ref["values"],ref["vectors"]
    norm=h.read(source/"meta.json")["norm"]
    with (EVIDENCE/"cpu-forensics.csv").open(newline="",encoding="utf8") as stream:
        rows=list(csv.DictReader(stream))
    h.require(len(rows)==count,"Unscored export inventory mismatch")
    for i,row in enumerate(rows):
        h.require(row["call"]==f"call-{i}" and row["score_status"]=="UNSCORED_MISSING_TRUST_RECEIPTS",
                  "Unscored export disposition drift")
        with np.load(EVIDENCE/f"call-{i}.npz",allow_pickle=False) as pair:
            metrics=validate(a,pair["values"],pair["vectors"],values,basis,norm,h.LIMITS,True)
        actual=(metrics["maximum_absolute_residual"],metrics["maximum_absolute_eigenvalue_error"],
                metrics["orthogonality_error_frobenius"],max(metrics["backward_errors"]),metrics["subspace_sine"])
        archived=[float(row[m]) for m in ("residual","eigenvalue","orthogonality","backward","subspace")]
        np.testing.assert_allclose(actual,archived,rtol=1e-7,atol=2e-14)


def completed(root, reg):
    h.require(reg["limits"]==h.LIMITS and h.digest(root/"registration.json")==reg["pin"],
              "Stage J registration or accuracy settings changed")
    h.require(reg.get("interruption") and (root/"development"/"nominations.json").is_file(),
              "Final-only route requires the completed registered continuation")
    references = {str(t):{} for t in e.TRAJECTORIES}
    inputs = {}
    counts = Counter()
    evaluation_pins = {}
    for t, case, path, records in live.replay_references(reg,independent=True):
        inputs[t,case] = path
        references[str(t)][case] = median(row["valid_seconds"] for row in records)
        counts["reference"] += 4
    live.seed_reserved_slot(reg,references,True)
    development = root/"development"
    names = {f"t{job['trajectory']}-r{job['round']}-{job['arm']}" for job in e.schedule()}
    h.require({p.name for p in development.iterdir()}==names|{"registration.json","campaign.lock","nominations.json"},
              "Unexpected development reservation or evidence")
    sealed_slots = []
    seen = set()
    decisions = Counter()
    for job in e.schedule():
        t,r,arm = (job[key] for key in ("trajectory","round","arm"))
        slot = development/f"t{t}-r{r}-{arm}"
        archived = slot_record(slot,job)
        raw = h.read(slot/"proposal.json")["raw"] if (slot/"proposal.json").is_file() else ""
        if arm=="deterministic":
            h.require(live.parse(raw)==reg["queue"][str(t)][r-1],"Deterministic proposal differs")
        else:
            inbox = root/"proposals"/slot.name
            h.require(inbox.is_dir(), "Missing proposal transport evidence")
            if raw:
                account = "LobAgentA" if arm=="runtime_only" else "LobAgentB"
                h.require(live.canary_receipt(inbox,account)==raw,"Saved agent proposal differs")
        from json import dumps
        try:
            policy = live.parse(raw)
        except ValueError:
            policy = None
        key = (t,arm,dumps(policy,sort_keys=True))
        reason = "invalid_submission" if policy is None else "duplicate" if key in seen else "evaluated"
        seen.add(key)
        h.require(archived["proposal"]==raw and archived["config"]==policy and
                  archived["status"]==("RETURNED" if reason=="evaluated" else "NOT_RUN") and
                  bool(archived["measured"])==(reason=="evaluated"),"Unexpected slot disposition")
        decisions[reason] += 1
        sealed_slots.append((job, archived))
    expected_inboxes={name for name in names if not name.endswith("-deterministic")}
    h.require({p.name for p in (root/"proposals").iterdir()}==expected_inboxes,"Unknown proposal evidence")

    def revalidate(job, policy):
        output = {}
        for case in e.DEVELOPMENT:
            t,r,arm = (job[key] for key in ("trajectory","round","arm"))
            name = f"t{t}-r{r}-{arm}-{case}"
            path = root/"evaluations"/name
            n,largest,fmt = h.CASES[case]
            spec = dict(case=case,n=n,largest=largest,sparse=fmt)
            if name==reg["interruption"]["interrupted_batch"]:
                pin = reg["interruption"]["startup_evaluations"][name]
                reservation = h.read(path/"reservation.json")
                h.require(h.seal(path)=={"reservation.json":pin} and reservation["policy"]==policy,
                          "Interrupted batch reservation drift")
                unscored_evidence(inputs[t,case],reservation,reg["interruption"]["executed_unscored"])
                rows = unscored_rows()
                counts["unscored"] += reg["interruption"]["executed_unscored"]
            else:
                source = inputs[t,case]
                rows = dispatch.batch(path,spec,source,policy,dispatch.profile(reg["costs"][case]),reg,verify=True)
                verified = independent(path,spec,source,h.read(path/"result.json"))
                counts["development"] += len(verified["rows"])
                counts["valid"] += sum(row["valid"] for row in verified["rows"])
                pin = h.digest(path/"manifest.json")
            output[case] = rows
            evaluation_pins[name] = pin
        return output

    expected = dict(design_commitment=reg["pin"],schedule=e.schedule(),references=references,
                    deterministic=reg["queue"])
    h.require(h.read(development/"registration.json")==expected,"Development registration drift")
    candidate_rows = {(t,a):{} for t in e.TRAJECTORIES for a in e.ARMS}
    closed = []
    for job, archived in sealed_slots:
        t,r,arm = (job[key] for key in ("trajectory","round","arm"))
        if archived["measured"]:
            outcome = revalidate(job,archived["config"])
            operating_rows(outcome)
            h.require(outcome==archived["measured"],"Sealed slot numerical or timing replay differs")
            candidate_rows[t,arm][r] = outcome
        closed.append((t,r,arm))
    nominations = {key:e.nominate(rows,references[str(key[0])]) for key,rows in candidate_rows.items()}
    h.require(h.read(development/"nominations.json")==dict(slots=[list(s) for s in closed],
              nominees={f"{t}:{a}":v for (t,a),v in nominations.items()}),"Frozen nomination replay differs")
    base = {p.name for p in (root/"evaluations").iterdir() if not p.name.startswith("final-")}
    h.require(base==set(evaluation_pins),"Unknown or unreconciled development batch")
    return nominations, closed, dict(counts), dict(decisions), evaluation_pins
