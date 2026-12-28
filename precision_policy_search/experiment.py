"""Offline Stage J design, feedback boundary and holdout release checks."""
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean, median
import json
import math
import sys

from phase3_calibrate import broker as stage_i
from .config import parse, deterministic_candidates

HERE=Path(__file__).parent
DESIGN=HERE/"registration.json"
DIGEST=HERE/"registration.sha256"
HOLDOUT=stage_i.h.gap.PRIVATE/"phase3-stage-j-holdout-v1"
ARMS=("deterministic","runtime_only","correctness_aware")
DEVELOPMENT=("fashion8192","grid48x60","thermal1")
SLOTS=4
TRAJECTORIES=(1,2)
BASELINES=("M0","F17","F25")


def schedule():
    return [dict(trajectory=trajectory,round=round_id,arm=ARMS[(offset+rank)%3])
            for trajectory in TRAJECTORIES for round_id in range(1,SLOTS+1)
            for offset in [(round_id-1+trajectory-1)%3] for rank in range(3)]


def deterministic_queue(cost_scores, trajectory):
    """Cost-rank the families, then retain diversity under a four-slot budget."""
    groups={}
    for config in deterministic_candidates():
        encoded=json.dumps(config,sort_keys=True)
        score=cost_scores.get(encoded)
        if type(score) not in (int,float) or not math.isfinite(score) or score<=0:
            raise ValueError("Each policy needs a positive frozen cost score")
        groups.setdefault(config["family"],[]).append((score,encoded))
    for options in groups.values():
        options.sort()
    offset=trajectory-1
    if offset not in (0,1):
        raise ValueError("Unknown trajectory")
    choices=[options[min(offset,len(options)-1)] for options in groups.values()]
    return [parse(text) for _,text in sorted(choices)]


def feedback(arm, rows):
    """Return common clocks with a separate numerical allowlist for Agent B."""
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    out=[]
    for row in rows:
        common={k:row[k] for k in ("workload","repeat","status","solver_seconds","total_seconds")}
        if common["status"] not in ("RETURNED","ERROR","INTERRUPTED","TIMEOUT","SKIPPED","NOT_RUN"):
            raise ValueError("Expected an execution status independent of numerical validity")
        if arm=="correctness_aware":
            common["numerical"]={k:row.get(k) for k in ("residual","backward","eigenvalue","orthogonality",
                                                       "subspace","native_count","iterations","valid")}
        out.append(common)
    return out


def nominate(candidates, references):
    """Compare complete, valid development sets using reference-normalized medians."""
    if not references or any(not math.isfinite(v) or v<=0 for v in references.values()):
        raise ValueError("Expected complete positive development reference times")
    scores=[]
    for slot,groups in candidates.items():
        if set(groups)!=set(references):
            continue
        if any(len(rows)!=3 or not all(r["valid"] for r in rows) for rows in groups.values()):
            continue
        normalized=geometric_mean(median(r["valid_seconds"] for r in rows)/references[workload]
                                  for workload,rows in groups.items())
        scores.append((normalized,slot))
    return min(scores)[1] if scores else "M0"


def released_holdout(root, commitment, nominations, closed_slots):
    """Require all reservations and nominations before even reading sealed paths."""
    expected_slots={(p["trajectory"],p["round"],p["arm"]) for p in schedule()}
    expected_nominations={(trajectory,arm) for trajectory in TRAJECTORIES for arm in ARMS}
    if set(closed_slots)!=expected_slots or set(nominations)!=expected_nominations:
        raise ValueError("Holdout remains sealed until all slots close and all nominations freeze")
    if any(value!="M0" and (type(value) is not int or value not in range(1,SLOTS+1))
           for value in nominations.values()):
        raise ValueError("Invalid nomination")
    seal=root/"seal.json"
    if stage_i.h.digest(seal)!=commitment:
        raise ValueError("Holdout seal mismatch")
    records=stage_i.h.read(seal)["files"]
    if not records or any(Path(name).name!=name or stage_i.h.digest(root/name)!=digest
                          for name,digest in records.items()):
        raise ValueError("Holdout contents changed")
    return records


def specification():
    archive,pin=stage_i.active_registration()
    h=stage_i.h
    if h.digest(stage_i.ROOT/"registration.json")!=h.digest(pin) or stage_i.sealed_prefix(stage_i.ROOT,archive["jobs"])!=8:
        raise ValueError("Stage I archive incomplete")
    sources=[*HERE.glob("*.py"),HERE/"Start.ps1",h.REPO/"STAGE_J_POLICY_DISCOVERY_PROTOCOL.md",
             h.REPO/"stage_i_results/predict.py"]
    return dict(kind="offline design registration",runtime=h.PIN,validators=archive["validators"],
                limits=h.LIMITS,parent=h.digest(pin),stage_i_manifests=[
                    h.digest(stage_i.ROOT/f"batch-{i:03}"/"manifest.json") for i in range(8)],
                sources={str(p.relative_to(h.REPO)):h.digest(p) for p in sources},
                jobs=schedule(),policy_space=list(deterministic_candidates()),development=DEVELOPMENT,
                development_seeds=[9921,9922],trajectory_count=2,slots_per_arm=4,repetitions=dict(warmups=1,measured=3),
                holdout_baselines=BASELINES,
                holdout_definitions=["KMNIST 4096 leading","thermomech_TK leading","rotated-3072 smallest"],
                costs=dict(candidate_calls=288,development_reference_calls=24,
                           holdout_nominee_calls=72,holdout_reference_calls=36,total_maximum_calls=420),
                holdout_commitment=None,live_enabled=False)


def run(action):
    spec=specification()
    h=stage_i.h
    if action=="register":
        h.save(DESIGN,spec)
        with DIGEST.open("x",encoding="ascii") as f:
            f.write(h.digest(DESIGN)+"\n")
        return
    if action!="plan":
        raise ValueError("The design registration has no live execution authority")
    if h.read(DESIGN)!=json.loads(json.dumps(spec)) or h.digest(DESIGN)!=DIGEST.read_text().strip():
        raise ValueError("Stage J design identity mismatch")
    print(h.digest(DESIGN))
    print("24 proposal slots, 420 maximum planned calls, live launch disabled")
    print("Holdout commitment:", "pending" if spec["holdout_commitment"] is None else "registered")
    print("Stage J needs a sealed holdout, frozen cost profiles and verified proposal/GPU session integration.")
    print("Schedule:",json.dumps(spec["jobs"]))


if __name__=="__main__":
    run(sys.argv[1])
