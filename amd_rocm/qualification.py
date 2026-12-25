"""Synthetic, deployment-only qualification gate."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from amd_rocm.common import QUALIFICATION_INTERRUPTED, digest, read, require, save
from amd_rocm.report import batches


def verify(root, fixture, receipt):
    command = [sys.executable, "-B", "-m", "amd_rocm.run", "verify", "qualification",
               "--fixture", str(fixture)]
    subprocess.run(command + ["--root", str(root)], check=True)
    entries = list(batches(root))
    require(len(entries) == 4, "Expected four qualification batches")
    for index, (folder, job, rows) in enumerate(entries):
        expected = ["VALID", "NOT_RUN", "NOT_RUN", "NOT_RUN"] if index == 0 else ["VALID"] * 4
        require([row["outcome"] for row in rows] == expected, f"Numerical or recovery gate: {folder.name}")
        require(read(folder / "exit.json")["exit_code"] == (QUALIFICATION_INTERRUPTED if index == 0 else 0),
                f"Worker exit gate: {folder.name}")
        returned = 1 if index == 0 else 4
        require({p.name for p in folder.glob("call-*.npz")} ==
                {f"call-{i}.npz" for i in range(returned)}, f"NPZ call slots: {folder.name}")
        require({p.name for p in folder.glob("call-*.json")} ==
                {f"call-{i}.json" for i in range(returned)}, f"Receipt call slots: {folder.name}")
        for i in range(returned):
            with np.load(folder / f"call-{i}.npz", allow_pickle=False) as data:
                require(set(data.files) == {"values", "vectors"} and
                        data["values"].shape == (8,) and data["vectors"].shape == (512, 8) and
                        all(data[key].dtype == np.float64 for key in data.files),
                        f"FP64 eigenpair archive schema: {folder.name}/call-{i}")
        traces = [json.loads(line) for line in (folder / "screen.jsonl").read_text().splitlines()]
        require(len(traces) == returned, f"Screen trace schema: {folder.name}")
        if job.get("diagnostic"):
            probe = read(folder / "calibration.json")
            require(probe["mode"] == "F25" and probe["n"] == 512 and
                    {"product64", "product32", "qr_rank"} <=
                    {item["operation"] for item in probe["microbench"]["rows"]},
                    "Stage I diagnostic archive schema")

    with tempfile.TemporaryDirectory(prefix="amd-manifest-check-") as temp:
        copy = Path(temp) / "run"
        shutil.copytree(root, copy)
        with (copy / "batch-000" / "call-0.npz").open("ab") as stream:
            stream.write(b"qualification corruption sentinel")
        result = subprocess.run(command + ["--root", str(copy)], capture_output=True, text=True)
        require(result.returncode != 0 and "Batch changed: batch-000" in result.stderr,
                "Manifest verification failed to reject a changed eigenpair archive")

    save(receipt, dict(outcome="PASS", terminal_sha256=digest(root / "terminal.json"),
                       valid_calls=13, recovered_not_run=3, tamper_rejected=True))
    print(f"Qualification PASS. Receipt saved to {receipt}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    verify(args.root, args.fixture, args.receipt)
