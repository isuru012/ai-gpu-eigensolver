"""Register the main schedule and check private stage boundaries."""
import argparse
import json
from pathlib import Path
import re

from ai_lobpcg.broker import PACKAGE, VENDOR, digest, read_json, verify_manifest
from gpu_autotune.run import atomic


def schedule():
    return [
        {"pair": f"pair-{pair:02d}", "slot": slot,
         "order": ["A", "B"] if (pair + slot) % 2 == 0 else ["B", "A"]}
        for pair in range(1, 4) for slot in range(1, 11)
    ]


def register(path, holdout, commitment):
    if path.exists():
        raise FileExistsError(path)
    if not re.fullmatch(r"[a-f0-9]{64}", commitment) or digest(holdout / "seal.json") != commitment:
        raise ValueError("Holdout seal differs from its committed digest")
    metadata = read_json(holdout / "seal.json")
    if set(metadata["files"]) != {"fashion.npz", "grid.npz"}:
        raise ValueError("Expected two sealed holdout workloads")
    for name, sha in metadata["files"].items():
        if digest(holdout / name) != sha:
            raise ValueError("A sealed holdout file failed its digest")
    protocol = read_json(PACKAGE / "protocol.json")
    if protocol["seeds"] != [71, 72] or protocol["proposals"] != 10:
        raise ValueError("Frozen main protocol differs from the registered design")
    atomic(path, {"protocol": protocol, "holdout_sha256": commitment, "schedule": schedule(),
                  "selection": "all-valid minimum geometric mean of workload median upload-to-host-return ratios; baseline wins ties",
                  "tracker_note": "The harness always supplies a non-null tracker. Preserve its callback contract and recorded convergence. A tracker=None branch is inactive."})


def verify_round(root, pair, slot):
    """Require both immutable proposals before releasing any round feedback."""
    if (pair, slot) not in {(r["pair"], r["slot"]) for r in schedule()}:
        raise ValueError("Unregistered round")
    packets = {}
    for arm in ("A", "B"):
        proposal = root / pair / arm / f"proposal-{slot:03d}"
        verify_manifest(proposal)
        packet = read_json(proposal / "feedback.json")
        if arm == "A":
            allowed = {"case", "seed", "repeat", "status", "solver_seconds", "total_seconds"}
            if set(packet) != {"build", "attempts"} or any(set(row) != allowed for row in packet["attempts"]):
                raise ValueError("Runtime-only packet failed its allowlist")
        packets[arm] = packet
    return packets


def reserve_proposal(root, pair, slot, arm):
    """Record an immutable intent before inference so an interrupted call is never replayed."""
    if arm not in ("A", "B"):
        raise ValueError("Unknown arm")
    rounds = [(row["pair"], row["slot"]) for row in schedule()]
    if (pair, slot) not in rounds or read_json(root / "registration.json")["schedule"] != schedule():
        raise ValueError("Unregistered proposal")
    for earlier_pair, earlier_slot in rounds[:rounds.index((pair, slot))]:
        if not (root / earlier_pair / f"release-{earlier_slot:03d}.json").is_file():
            raise ValueError("An earlier balanced round has not released feedback")
    directory = root / pair / arm
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"intent-{slot:03d}.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump({"pair": pair, "slot": slot, "arm": arm}, stream)
    return target


def freeze_nominations(root):
    """Require all six registered nomination records before final evaluation."""
    nominations = {}
    for pair in range(1, 4):
        for arm in ("A", "B"):
            key = f"pair-{pair:02d}/{arm}"
            path = root / key / "nomination.json"
            record = read_json(path)
            slot = record["slot"]
            if slot == "baseline":
                source = VENDOR / "solver.py"
            elif re.fullmatch(r"proposal-00[1-9]|proposal-010", slot):
                proposal = path.parent / slot
                verify_manifest(proposal)
                if not read_json(proposal / "summary.json")["valid"]:
                    raise ValueError("Nomination is not independently valid")
                source = proposal / "solver.py"
            else:
                raise ValueError("Unknown nomination slot")
            if Path(record["solver"]).resolve() != source.resolve() or digest(source) != record["sha256"]:
                raise ValueError("Nominated source hash changed")
            nominations[key] = digest(path)
    target = root / "frozen-nominations.json"
    if target.exists():
        raise FileExistsError(target)
    atomic(target, nominations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("commitment")
    args = parser.parse_args()
    register(args.registration, args.holdout, args.commitment)
