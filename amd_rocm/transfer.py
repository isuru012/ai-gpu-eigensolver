"""Researcher-only Stage J policy export after the upstream verification completes."""
import argparse
import json
from pathlib import Path
import re

from amd_rocm.common import digest, inventory, read, require, save
from amd_rocm.policy import profile
from precision_policy_search.config import parse

CASES = ("fashion8192","grid48x60","thermal1")
ARMS = ("deterministic", "runtime_only", "correctness_aware")
LABELS = {f"{t}:{arm}" for t in (1,2) for arm in ARMS}


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_bundle(data):
    require(data["format"] == 1 and set(data["nominations"]) == LABELS, "Six frozen Stage J nominations required")
    require(set(data["costs"]) == set(CASES), "Wrong case calibration set")
    require(all(sha(data[name]) for name in ("registration", "freeze", "final", "holdout_commitment")),
            "Missing Stage J provenance hashes")
    for case in CASES:
        profile(data["costs"][case])
    for entry in data["nominations"].values():
        parse(json.dumps(entry["policy"]))
        slot = entry["slot"]
        require((type(slot) is int and 1 <= slot <= 4 and sha(entry["manifest"])) or
                (slot == "M0" and entry["policy"] == {"family":"fp64"} and entry["manifest"] is None),
                "Unregistered nomination")


def export(root, out):
    registration = read(root / "registration.json")
    final = read(root / "final.json")
    dev = root / "development"
    freeze = read(dev / "nominations.json")
    expected = {(t, r, a) for t in (1,2) for r in range(1,5) for a in ARMS}
    require(len(freeze["slots"]) == 24 and {tuple(row) for row in freeze["slots"]} == expected,
            "Stage J development ledger incomplete")
    require(set(freeze["nominees"]) == LABELS and isinstance(final,list) and bool(final),
            "Stage J final evaluation incomplete")
    for t, r, a in expected:
        folder = dev / f"t{t}-r{r}-{a}"
        require(read(folder / "manifest.json") == inventory(folder, ("manifest.json",)),
                f"Stage J slot identity mismatch: {folder.name}")
        require(read(folder / "reservation.json") == dict(trajectory=t, round=r, arm=a),
                f"Stage J reservation mismatch: {folder.name}")
    nominees = {}
    for label, slot in freeze["nominees"].items():
        t, arm = label.split(":")
        if slot == "M0":
            policy, pin = {"family":"fp64"}, None
        else:
            folder = dev / f"t{t}-r{slot}-{arm}"
            result = read(folder / "result.json")
            require(result["status"]=="RETURNED", "Nomination lacks measured evidence")
            policy, pin = result["config"], digest(folder / "manifest.json")
        require(any(row["label"] == f"t{t}-{arm}" for row in final), "Final nomination absent")
        nominees[label] = dict(slot=slot, policy=policy, manifest=pin)
    bundle = dict(format=1, registration=digest(root / "registration.json"),
                  freeze=digest(dev / "nominations.json"), final=digest(root / "final.json"),
                  holdout_commitment=registration["holdout"],
                  costs={case:registration["costs"][case] for case in CASES}, nominations=nominees)
    check_bundle(bundle)
    save(out,bundle)
    print(digest(out), out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("completed_stage_j", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    export(args.completed_stage_j, args.output)
