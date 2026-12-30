"""Copy-only checkpoint for the local Stage L cloud controller."""
import argparse
from pathlib import Path
import tarfile
import tempfile

from stage_k.common import digest, inventory, read, require, save
from stage_l.package import pins
from stage_l_ablation.cloud_session import DIAG, PLAN, unpack

PLANS = {"3090-cost-only": PLAN, "3090-fresh-sparse": DIAG / "3090.json"}
INVENTORY = "CHECKPOINT_INVENTORY.json"


def check(root, state):
    require(not (state / "runs").is_symlink(), "Run directory cannot be a symlink")
    for path in (state / "runs").iterdir():
        require(path.name in PLANS and path.is_dir() and not path.is_symlink(), "Unexpected run directory")
        plan = root / PLANS[path.name]
        rows = read(plan)
        inputs = {}
        for row in rows:
            folder = (root / row["fixture"]).resolve()
            if str(folder) not in inputs:
                inputs[str(folder)] = inventory(folder)
        batches = sorted(path.glob("batch-*"))
        if not batches and not (path / "registration.json").exists():
            continue
        require(read(path / "registration.json") == dict(plan=digest(plan), sources=pins(), inputs=inputs),
                "Checkpoint registration mismatch")
        require(len(batches) <= len(rows), "Too many batches")
        for i, batch in enumerate(batches):
            require(batch.name == f"batch-{i:03}", "Noncontiguous batch records")
            row = rows[i]
            folder = str((root / row["fixture"]).resolve())
            require(read(batch / "reservation.json") == {**row, "fixture": folder, "inputs": inputs[folder]},
                    "Checkpoint reservation mismatch")
            seal = batch / "manifest.json"
            if seal.exists():
                require(read(seal) == inventory(batch, ("manifest.json",)), "Sealed batch changed")
            else:
                require(i == len(batches) - 1, "Interrupted reservation must be last")


def backup(root, output):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        check(root, root)
        files = {}
        for name in ("runs", "logs", "environment"):
            folder = root / name
            if folder.is_dir():
                files.update({f"{name}/{p}": h for p, h in inventory(folder).items()
                              if not p.endswith("/.lock")})
        save(staging / INVENTORY, files)
        with tarfile.open(output, "x:") as stream:
            stream.add(staging / INVENTORY, arcname=INVENTORY)
            for name in sorted(files):
                stream.add(root / name, arcname=name, recursive=False)


def restore(root, archive, pin):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        unpack(archive, staging, pin)
        files = read(staging / INVENTORY)
        require(files == inventory(staging, (INVENTORY,)), "Checkpoint file checksums")
        names = ("runs", "logs", "environment")
        require(all(Path(p).parts[0] in names for p in files), "Unexpected checkpoint file")
        (staging / "runs").mkdir(exist_ok=True)
        check(root, staging)
        require(all(not (root / name).exists() and not (root / name).is_symlink() for name in names),
                "Restore requires unused local state directories")
        for name in names:
            (staging / name).mkdir(exist_ok=True)
            (staging / name).rename(root / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("backup", "restore"))
    cli.add_argument("archive", type=Path)
    cli.add_argument("pin", nargs="?")
    args = cli.parse_args()
    if args.action == "backup":
        backup(Path.cwd(), args.archive)
    else:
        restore(Path.cwd(), args.archive, args.pin)
