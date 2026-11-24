"""Create a streaming checksum inventory of application outputs."""
import csv
import json

from gpu_application.fixtures import digest
from gpu_autotune.run import atomic, records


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
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".npz", ".txt"}
             and p.name != "manifest.json"]
    atomic(root / "manifest.json", {p.relative_to(root).as_posix(): {"sha256": digest(p), "bytes": p.stat().st_size}
                                    for p in sorted(files)})



