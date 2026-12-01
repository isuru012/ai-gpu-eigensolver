"""Fingerprint the immutable deployment, including unexpected files and reparse points."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def require_plain(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        raise ValueError(f"Reparse point in trusted runtime: {path}")


def inventory(root, excluded=None):
    entries = {}
    require_plain(root)
    def fail(error):
        raise error
    for directory, folders, files in os.walk(root, onerror=fail):
        parent = Path(directory)
        for name in folders + files:
            path = parent / name
            require_plain(path)
            relative = path.relative_to(root).as_posix()
            if relative == excluded:
                continue
            entries[relative] = None if path.is_dir() else digest(path)
    return entries


def verify(root, expected):
    pin = root/"fingerprint.json"
    if not expected or digest(pin).lower()!=expected.lower():
        raise ValueError("Trusted runtime fingerprint does not match the researcher pin")
    if json.loads(pin.read_text(encoding="utf-8")) != inventory(root, pin.name):
        raise ValueError("Trusted runtime files differ from their fingerprint")
    return expected.lower()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["audit","seal","verify"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--sha256")
    args=parser.parse_args()
    if args.mode=="audit":
        print(f"Checked {len(inventory(args.root))} paths")
    elif args.mode=="seal":
        pin=args.root/"fingerprint.json"
        files=inventory(args.root)
        with pin.open("x",encoding="utf-8") as stream:
            json.dump(files,stream,sort_keys=True,indent=2)
            stream.write("\n")
        print(digest(pin))
    else:
        print(verify(args.root,args.sha256))


if __name__=="__main__":
    main()
