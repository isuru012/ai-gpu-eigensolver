"""Allowlisted package shared by local Windows and cloud Linux."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from stage_k.common import ROOT,digest,require

FILES="""ai_lobpcg/vendor/solver.py ai_lobpcg/vendor/LICENSE ai_lobpcg/vendor/source.json
phase3_mixed_precision/study.py phase3_mixed_precision/engine.py phase3_mixed_precision/config.json
phase3_review/prepare.py phase3_review/policies.py phase3_review/profile_payload.py
phase3_screen/adapter.py phase3_transfer/fixtures.py phase3_gap/fixtures.py
phase3_calibrate/model.py phase3_calibrate/probes.py precision_policy_search/config.py precision_policy_search/policy.py
gpu_application/fixtures.py gpu_convergence/analysis.py gpu_performance/cases.py
validation/eigenpair_checks.py validation/backward_error.py STAGE_K_PROTOCOL.md STAGE_K_RUNBOOK.md""".split()
FILES+=["stage_k/"+f for f in """common.py staging.py render.py frozen.py nvidia_payloads.json
    model.py fixtures.py run.py plans.py package.py lock.py bootstrap.sh test_stage_k.py""".split()]

def pins(): return {f:digest(ROOT/f) for f in FILES}

def build(out):
    content=json.dumps(pins(),sort_keys=True).encode()
    with tarfile.open(out,"x:gz") as tf:
        for f in FILES: tf.add(ROOT/f,arcname=f)
        m=tarfile.TarInfo("PORTABLE_MANIFEST.json");m.size=len(content)
        tf.addfile(m,io.BytesIO(content))
    print(digest(out),out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",nargs="?",type=Path)
    a=p.parse_args()
    if a.archive: build(a.archive)
    else: require(json.loads((ROOT/"PORTABLE_MANIFEST.json").read_text())==pins(),"Portable manifest mismatch")
