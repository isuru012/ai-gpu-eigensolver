"""Verify the adapter-only provenance link without changing the baseline identity."""
import argparse
import difflib
from pathlib import Path
import subprocess

from ai_lobpcg.broker import LIMITS_PATH, PACKAGE, VENDOR, digest, identity, read_json, verify_manifest
from ai_lobpcg.restricted import validator_fingerprints


def require_identity(recorded, current):
    if recorded != current:
        raise ValueError("Baseline identity differs outside the separately pinned proposal adapter")


def require_main_identity(recorded, current, certificate_sha256):
    if recorded == current:
        return
    # The accepted certificate predates the controller-only checkpoint commit.
    if certificate_sha256 != "28d7eee0290fc9b4e5e7aeae9399dac83ea68962b0dbf8fb1e39134af5c0a93f":
        raise ValueError("Unknown historical main certificate")
    before = recorded["git"]
    after = current["git"]
    require_identity(recorded, dict(current, git=before))
    subprocess.run(["git", "merge-base", "--is-ancestor", before, after], check=True)
    changed = subprocess.check_output(["git", "diff", "--name-only", before, after], text=True).splitlines()
    allowed = {"ai_lobpcg/Launch-Pilot.ps1", "ai_lobpcg/Start-ResearchSession.ps1",
               "ai_lobpcg/Invoke-MainCampaign.ps1", "ai_lobpcg/MAIN_CONTROLLER_CHECKPOINT.md",
               "ai_lobpcg/MAIN_EXPERIMENT_DRAFT.md", "ai_lobpcg/pilot_adapter/verify.py",
               "ai_lobpcg/pilot_adapter/main_broker.py", "ai_lobpcg/pilot_adapter/main_controller.py",
               "ai_lobpcg/pilot_adapter/main_registration.py", "ai_lobpcg/pilot_adapter/propose_main.py",
               "tests/test_main_controller.py", "tests/test_main_registration.py"}
    if set(changed) - allowed:
        raise ValueError("Checkpoint contains changes outside the main controller allowlist")


def verify(root, deployed_adapter, mxc=False, main_protocol=False):
    verify_manifest(root)
    certificate = root / "baseline.json"
    baseline = read_json(certificate)
    config = read_json(PACKAGE / "protocol.json")
    if not main_protocol:
        config.update(seeds=[71], repeats=2, proposals=2, gpu_seconds=300)
    limits = read_json(LIMITS_PATH)["independent_validation"]
    if (not baseline["passed"] or baseline["device"] != "cuda" or baseline["protocol"] != config
            or baseline["limits"] != limits or baseline["source_sha256"] != digest(VENDOR / "solver.py")):
        raise ValueError("Baseline solver, protocol or limits differ from the frozen pilot")
    current = identity(config, limits)
    if main_protocol:
        require_main_identity(baseline["identity"], current, digest(certificate))
    else:
        require_identity(baseline["identity"], current)
    pin = current["protected_runtime_sha256"]
    expected_validator = validator_fingerprints(PACKAGE.parent)
    for role in ("upstream", "local"):
        integrity = read_json(root / role / "integrity.json")
        if (not pin or integrity["runtime_before"] != pin or integrity["runtime_after"] != pin
                or integrity["validator_sha256"] != expected_validator):
            raise ValueError("Baseline runtime or validator fingerprint mismatch")
    directory = Path(__file__).parent
    link = read_json(directory / ("provenance_mxc.json" if mxc else "provenance.json"))
    original = PACKAGE / "propose.py"
    corrected = directory / ("propose_mxc.py" if mxc else "propose.py")
    diff = "".join(difflib.unified_diff(
        original.read_bytes().decode().splitlines(True), corrected.read_bytes().decode().splitlines(True),
        "baseline/propose.py", f"pilot_adapter/{corrected.name}",
    ))
    if (main_protocol and not mxc):
        raise ValueError("Main protocol requires the registered MXC adapter")
    reference_matches = main_protocol or link["baseline_sha256"] == digest(certificate)
    if (not reference_matches
            or link["original_adapter_sha256"] != digest(original)
            or link["corrected_adapter_sha256"] != digest(corrected)
            or link["corrected_adapter_sha256"] != digest(deployed_adapter)
            or link["source_diff"] != diff or not link["reason"].strip()):
        raise ValueError("Unregistered proposal adapter or baseline")
    return link


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("adapter", type=Path, nargs="+")
    parser.add_argument("--mxc", action="store_true")
    parser.add_argument("--main-protocol", action="store_true")
    args = parser.parse_args()
    for adapter in args.adapter:
        verify(args.baseline, adapter, mxc=args.mxc, main_protocol=args.main_protocol)
    print("Baseline identity and proposal adapter provenance verified")
