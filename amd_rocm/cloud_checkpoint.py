"""Portable checkpoint format for the managed AMD workspace."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

from amd_rocm.common import digest, require, save

ROOTS = {"fixtures", "runs", "reports", "artifacts", "history", "environment"}
FILES = {"rocm-wheels.lock"}
MANIFEST = "CHECKPOINT.json"


def allowed(name):
    path = PurePosixPath(name)
    return (path.as_posix() == name and not path.is_absolute() and
            all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and not part.endswith(".") and
                not re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part, re.I)
                for part in path.parts) and
            (name in FILES or len(path.parts) > 1 and path.parts[0] in ROOTS) and
            (path.parts[0] != "artifacts" or len(path.parts) > 2 and path.parts[1] == "application-inputs"))


def contents(root):
    entries = {}
    for area in sorted(ROOTS | FILES):
        path = root / area
        require(not path.is_symlink(), f"Symbolic link in checkpoint: {area}")
        for item in sorted(path.rglob("*")) if path.is_dir() else [path] if path.exists() else []:
            require(not item.is_symlink(), f"Symbolic link in checkpoint: {item.name}")
            if item.is_dir():
                continue
            name = item.relative_to(root).as_posix()
            require(item.is_file() and allowed(name), f"Unsupported checkpoint file: {name}")
            entries[name] = {"size": item.stat().st_size, "sha256": digest(item)}
    return entries


def snapshot(root, archive, session, source):
    entries = contents(root)
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp) / MANIFEST
        save(manifest, dict(format=1, session=session, source=source, files=entries))
        with tarfile.open(archive, "x:gz", compresslevel=1) as tar:
            tar.add(manifest, arcname=MANIFEST, recursive=False)
            for name in entries:
                tar.add(root / name, arcname=name, recursive=False)
    return verify(archive, source=source, session=session)


def verify(archive, source, session=None, extract=None):
    with tarfile.open(archive, "r:gz") as tar:
        first = tar.next()
        require(first is not None and first.isfile() and first.name == MANIFEST and
                first.size <= 32 * 1024**2, "Missing or oversized checkpoint manifest")
        manifest = json.load(tar.extractfile(first))
        require(manifest["format"] == 1 and manifest["source"] == source and
                (session is None or manifest["session"] == session), "Checkpoint provenance mismatch")
        members = manifest["files"]
        require(all(allowed(name) for name in members), "Unsupported checkpoint path")
        # Windows and Linux must agree on path identity.
        require(len({name.casefold() for name in members}) == len(members), "Colliding checkpoint paths")
        seen = set()
        while (member := tar.next()) is not None:
            name = member.name
            require(member.isfile() and name in members and name not in seen,
                    f"Unexpected checkpoint entry: {name}")
            seen.add(name)
            pin = members[name]
            require(member.size == pin["size"], f"Checkpoint size mismatch: {name}")
            target = extract / name if extract is not None else None
            digestor = sha256()
            with tar.extractfile(member) as stream:
                if target is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") if target is not None else nullcontext() as output:
                    for block in iter(lambda: stream.read(1024**2), b""):
                        digestor.update(block)
                        if output is not None:
                            output.write(block)
            require(digestor.hexdigest() == pin["sha256"], f"Checkpoint digest mismatch: {name}")
        require(seen == set(members), "Missing checkpoint entries")
    return manifest


def restore(root, archive, source, session):
    receipt = f"history/{session}/restored-{digest(archive)}.json"
    if (root / receipt).is_file():
        return
    require(not any((root / name).exists() for name in ROOTS | FILES),
            "Restore requires a fresh project workspace")
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        stage = Path(temp)
        manifest = verify(archive, source=source, extract=stage)
        # Single same-filesystem rename publishes the restored data. Immutable
        # source files remain under the same absolute path used in registration.
        require(contents(stage) == manifest["files"], "Restored workspace differs")
        (stage / receipt).parent.mkdir(parents=True, exist_ok=True)
        save(stage / receipt, dict(from_session=manifest["session"], source=source))
        shutil.copytree(root, stage, dirs_exist_ok=True)
        old = root.with_name(root.name + ".before-restore")
        root.rename(old)
        try:
            stage.rename(root)
        except OSError:
            old.rename(root)
            raise
        shutil.rmtree(old)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("snapshot", "check-current", "restore"))
    cli.add_argument("root", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("source")
    cli.add_argument("--session")
    args = cli.parse_args()
    if args.action == "snapshot":
        snapshot(args.root, args.archive, args.session, args.source)
    elif args.action == "restore":
        restore(args.root, args.archive, args.source, args.session)
    else:
        manifest = verify(args.archive, source=args.source, session=args.session)
        require(contents(args.root) == manifest["files"], "Workspace changed since backup")
