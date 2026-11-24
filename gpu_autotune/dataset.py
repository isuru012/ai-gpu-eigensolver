"""Materialize the attempt ledger and verify its archived inputs and eigenpairs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gpu_baseline.common import read_json, sha256
from gpu_autotune.run import assess, atomic, fixture, lock, records
from gpu_autotune.plan import array_digest


def export_dataset(root):
    rows = records(root)
    with (root / "attempts.jsonl.tmp").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    (root / "attempts.jsonl.tmp").replace(root / "attempts.jsonl")
    columns = sorted({key for row in rows for key in row})
    with (root / "attempts.csv.tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    (root / "attempts.csv.tmp").replace(root / "attempts.csv")
    files = [p for p in root.iterdir() if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".npz"}
             and p.name != "manifest.json"]
    atomic(root / "manifest.json", {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                                    for p in sorted(files)})


def verify(root):
    manifest = read_json(root / "manifest.json")
    for name, entry in manifest.items():
        path = root / name
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Archive mismatch: {path}")
    rows = records(root)
    if rows != [json.loads(line) for line in (root/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]:
        raise ValueError("JSONL differs from checkpoints")
    limits = read_json(root/"run.json")["identity"]["limits"]
    checked = 0
    for row in rows:
        if "eigenpairs_file" not in row:
            continue
        export = root / row["eigenpairs_file"]
        if sha256(export) != row["eigenpairs_sha256"] or sha256(root/row["input_file"]) != row["input_sha256"]:
            raise ValueError(f"Attempt checksum mismatch: {row['attempt_id']}")
        matrix, initial, spectrum, reference, _, _ = fixture(row, root)
        if array_digest(initial) != row["initial_sha256"]:
            raise ValueError(f"Initialization mismatch: {row['attempt_id']}")
        with np.load(export, allow_pickle=False) as data:
            try:
                metrics = assess(row, matrix, spectrum, reference, data["eigenvalues"], data["eigenvectors"], limits)
            except ValueError as error:
                if row.get("validation_error") == str(error) and row.get("status") == "ERROR":
                    checked += 1
                    continue
                raise
        if metrics["validation_status"] != row.get("validation_status"):
            raise ValueError(f"Validation mismatch: {row['attempt_id']}")
        checked += 1
    print(f"Verified {len(manifest)} files and revalidated {checked} eigenpair exports.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with lock(args.output / ".lock"):
        verify(args.output)


if __name__ == "__main__":
    main()

