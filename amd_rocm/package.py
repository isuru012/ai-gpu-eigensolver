"""Explicit portable source allowlist. The archive contains no datasets."""
import argparse
from pathlib import Path
import tarfile
import tempfile
from amd_rocm.common import ROOT, digest, require, save

FILES = """ai_lobpcg/vendor/solver.py ai_lobpcg/vendor/LICENSE ai_lobpcg/vendor/source.json
phase3_mixed_precision/study.py phase3_mixed_precision/engine.py phase3_mixed_precision/config.json
phase3_review/prepare.py phase3_review/policies.py phase3_review/profile_payload.py
phase3_screen/adapter.py phase3_transfer/fixtures.py phase3_gap/fixtures.py
phase3_calibrate/probes.py phase3_calibrate/model.py
precision_policy_search/config.py precision_policy_search/policy.py
gpu_application/fixtures.py gpu_convergence/analysis.py gpu_performance/cases.py
validation/eigenpair_checks.py validation/backward_error.py
AMD_CROSS_PLATFORM_PROTOCOL.md AMD_CLOUD_RUNBOOK.md""".split()


def files():
    portable = """__init__.py bootstrap.sh cloud_checkpoint.py cloud_remote.sh common.py fixtures.py nvidia_payloads.json
    package.py plans.py policy.py qualification.py render.py report.py run.py session.sh stage_h_reference.json
    staging.py test_portable.py transfer.py validation.py wheel_lock.py worker.py"""
    return sorted(FILES + ["amd_rocm/" + name for name in portable.split()])


def identity():
    result = {}
    for name in files():
        path = ROOT / name
        require(path.is_file() and path.resolve() == path, f"Expected a regular source file: {name}")
        result[name] = digest(path)
    return result


def build(output):
    with tempfile.TemporaryDirectory() as folder:
        manifest = Path(folder) / "PORTABLE_MANIFEST.json"
        save(manifest, identity())
        with tarfile.open(output, "x:gz") as archive:
            for name in files():
                archive.add(ROOT / name, arcname=name, recursive=False)
            archive.add(manifest, arcname=manifest.name, recursive=False)
    print(digest(output), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
