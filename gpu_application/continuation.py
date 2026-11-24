"""Link a corrected held-out run to a frozen, already completed development campaign."""
import json

from gpu_application.fixtures import digest
from gpu_baseline.common import read_json


def checked_file(root, manifest, name):
    path = root/name
    if digest(path) != manifest[name]["sha256"]:
        raise ValueError(f"Historical checksum mismatch: {path}")
    return path


def continuation(parent, cfg, spec, limits):
    heldout = parent/spec["id"]
    manifest_file = heldout/"manifest.json"
    manifest = read_json(manifest_file)
    if "fixture.npz" in manifest or any(name.endswith(".npz") for name in manifest):
        raise ValueError("Continuation is only for a holdout blocked before producing a fixture")
    old = read_json(checked_file(heldout, manifest, "run.json"))
    attempts = checked_file(heldout, manifest, "attempts.jsonl")
    if old["config"] != cfg or old["spec"] != spec or old["limits"] != limits:
        raise ValueError("Continuation must preserve the historical design and independent gates")
    if "Fashion-MNIST archive digest mismatch" not in attempts.read_text(encoding="utf-8"):
        raise ValueError("No archived Fashion-MNIST digest failure")
    frozen_file = parent/"frozen-fashion.json"
    frozen = json.loads(frozen_file.read_text(encoding="utf-8-sig"))
    if frozen["development"] != "fashion4096/selection.json":
        raise ValueError("Unexpected development selection path")
    training = parent/"fashion4096"
    saved_manifest = read_json(training/"manifest.json")
    selection = checked_file(training, saved_manifest, "selection.json")
    sha = digest(selection)
    if sha != frozen["selection_sha256"].lower() or read_json(selection)["winner"] != frozen["candidate"]:
        raise ValueError("Historical frozen selection mismatch")
    return {
        "historical_campaign": parent.resolve().as_posix(),
        "historical_run_sha256": digest(heldout/"run.json"),
        "historical_manifest_sha256": digest(manifest_file),
        "historical_failed_attempts_sha256": digest(attempts),
        "historical_source": old["source"],
        "frozen_candidate": frozen["candidate"],
        "frozen_record_sha256": digest(frozen_file),
        "frozen_selection_sha256": sha,
        "reason": "Correct official Fashion-MNIST test-image archive MD5",
    }
