"""Run one small FP64 CUDA smoke through the protected worker broker."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from ai_lobpcg.broker import child, atomic, manifest, verify_manifest
from ai_lobpcg.inputs import LIMITS_PATH, VENDOR, stage_inputs, validate_result
from gpu_baseline.common import read_json


def main(root):
    root.mkdir(exist_ok=False)
    pin = os.environ["LOBPCG_RUNTIME_SHA256"]
    limits = read_json(LIMITS_PATH)["independent_validation"]
    try:
        with tempfile.TemporaryDirectory(prefix="lobpcg-worker-") as directory:
            job_root = Path(directory)
            shutil.copyfile(VENDOR / "solver.py", job_root / "solver.py")
            jobs, contexts = stage_inputs(job_root, {"seeds": [71], "warmups": 0, "repeats": 1},
                                          limits, cpu_fixture=True)
            source = read_json(VENDOR / "source.json")
            atomic(job_root / "worker.json", {"device": "cuda", "torch": source["version"],
                                             "revision": source["revision"], "jobs": jobs})
            atomic(root / "jobs.json", jobs)
            state, elapsed = child(job_root, "local", 60, root / "STOP")
            atomic(root / "execution.json", {"state": state, "elapsed_seconds": elapsed})
            for name in ("integrity.json", "environment.json", "worker-rows.jsonl", "worker.pid",
                         "stdout.txt", "stderr.txt"):
                if (job_root / name).is_file():
                    shutil.copyfile(job_root / name, root / name)
            if state != "OK":
                raise RuntimeError(f"GPU smoke worker failed: {state}")
            row = json.loads((root / "worker-rows.jsonl").read_text())
            integrity = read_json(root / "integrity.json")
            environment = read_json(root / "environment.json")
            if (integrity["runtime_before"] != pin or integrity["runtime_after"] != pin
                    or len(integrity["validator_sha256"]) != 19 or not environment["device"].startswith("cuda:")
                    or environment["worker_account"].casefold() != os.environ["LOBPCG_WORKER_ACCOUNT"].casefold()
                    or row["status"] != "RETURNED"):
                raise RuntimeError("GPU smoke execution integrity or identity mismatch")
            export = job_root / f"{row['id']}.npz"
            shutil.copyfile(export, root / export.name)
            with np.load(export, allow_pickle=False) as result:
                validation = validate_result(contexts[row["id"]], result["values"], result["vectors"], limits)
            valid = validation["validation_status"] == "PASS" and row["native_count"] >= jobs[0]["k"]
            atomic(root / "result.json", {"valid": valid, "solver": row, "validation": validation})
            if not valid:
                raise RuntimeError("Independent GPU smoke validation failed")
            pid = int((root / "worker.pid").read_text())
        if job_root.exists():
            raise RuntimeError("GPU smoke job directory remains")
        atomic(root / "cleanup.json", {"worker_pid": pid, "job_directory": str(job_root)})
    finally:
        atomic(root / "manifest.json", manifest(root))
        verify_manifest(root)
    print("One protected CUDA solve passed and its manifest verified")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
