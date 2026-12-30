"""Build and verify the selective cloud restore without executing a solver."""
import argparse
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

from stage_k.common import digest, inventory, read, require, save
from stage_l.design import EVAL
from stage_l.package import pins
from stage_l.run import fixtures, source
from stage_l_ablation.preflight import main as cost_preflight

SOURCE = "822c769228b52292eeec5603edfba18d8cf8aea45f87b7cfaaccde72f52e0bba"
INPUT = "ae0aa077229de5c29c84440dcf815e7d32431829b760bd41ee636b0b59b68001"
OVERLAY = "fcb20fc7207dec447cf4301809912a834f1fadc2f6ac66eeb6ba0fac692ca4e0"
DIAGNOSTIC = "25702be55467bced7bc257b951c4e90f632d9e6e0ecc7b49d9da940ee500926a"
DIAG = Path("stage-l-work/convergence-diagnostic")
PLAN = Path("plans/3090-cost-only.json")
RECEIPT = Path("stage_l_ablation/3090-registration.json")
MANIFEST = "STAGE_L_CLOUD_SESSION.json"
ADDITIONS = ("cloud_session.py", "test_cloud_session.py", "Run-Cloud.sh")
DOCS = ("STAGE_L_COST_ONLY_RUNBOOK.md", "STAGE_L_SPARSE_DIAGNOSTIC_PROTOCOL.md")


def unpack(archive, root, pin, select=lambda path: True):
    require(digest(archive) == pin, f"Archive checksum mismatch: {archive.name}")
    with tarfile.open(archive) as stream:
        seen = set()
        for member in stream:
            path = PurePosixPath(member.name)
            require(path.parts and not path.is_absolute() and ".." not in path.parts
                    and "\\" not in member.name and ":" not in member.name
                    and (member.isfile() or member.isdir()), "Unsafe archive member")
            if not select(path):
                continue
            dest = root.joinpath(*path.parts)
            require(path not in seen, f"Repeated archive member: {path}")
            seen.add(path)
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as out, stream.extractfile(member) as inp:
                    import shutil
                    shutil.copyfileobj(inp, out)


def diagnostic(root, require_registration=True):
    folder = root / DIAG
    design = read(folder / "design.json")
    require(design["calls_per_gpu"] == 32 and design["warmups_per_batch"] == 1
            and design["measured_per_batch"] == 3, "Diagnostic schedule size")
    plan = folder / "3090.json"
    require(digest(plan) == design["plans"]["3090"], "Diagnostic schedule hash")
    rows = read(plan)
    expected = [("sparse-dev", method) for method in ("F25", "F17", "F8", "M0")]
    expected += [("sparse-check", method) for method in ("M0", "F25", "F17", "F8")]
    require([(Path(row["fixture"]).name, row["method"]) for row in rows] == expected,
            "Diagnostic order")
    for row in rows:
        name = Path(row["fixture"]).name
        relative = DIAG / "fixtures" / name
        fixture = root / relative
        require(row == dict(fixture=relative.as_posix(), method=row["method"], label=row["method"],
                            hardware="3090", probe=False, cost=None, bundle=None, source_pin=None,
                            split="development" if name == "sparse-dev" else "diagnostic_check"),
                "Diagnostic solver settings")
        require(digest(fixture / "manifest.json") == design["fixture_pins"][name], "Diagnostic fixture pin")
        meta = fixtures(fixture)
        require(meta["k"] == 8 and meta["block"] == 13 and meta["tol"] == 5e-9
                and not meta["largest"] and meta["sparse"], "Diagnostic numerical settings")
        require(source(row["method"], meta, None)[0] == row["method"], "Diagnostic payload")
    receipt = dict(plan_sha256=digest(plan), fixture_pins=design["fixture_pins"], batches=8,
                   calls=32, design_sha256=digest(folder / "design.json"),
                   protocol_sha256=digest(root / DOCS[1]), source_archive_sha256=SOURCE)
    if require_registration:
        require(read(folder / "registration.json") == receipt, "Diagnostic registration changed")
    return receipt


def build(source_archive, inputs, overlay, diag_archive, output):
    from shutil import copyfile
    output = output.resolve()
    current = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        unpack(source_archive, root, SOURCE)
        unpack(inputs, root, INPUT, lambda p: p.parts[0] == "models" or
               len(p.parts) > 1 and p.parts[1] in (*EVAL, "fixture-pins.json"))
        unpack(overlay, root, OVERLAY, lambda p: p.parts[0] == "stage_l_ablation")
        unpack(diag_archive, root, DIAGNOSTIC, lambda p: p.parts[0] == "stage-l-work"
               and p.name != "3060ti.json")
        (root / "plans").mkdir()
        copyfile(root / "stage_l_ablation/3090-cost-only.json", root / PLAN)
        for n in (2048, 8192):
            receipt = f"3090-{n}.json"
            (root / "stage_l_ablation/cloud-receipts" / receipt).rename(root / "models" / receipt)
        for name in ADDITIONS:
            copyfile(current / "stage_l_ablation" / name, root / "stage_l_ablation" / name)
        for doc in DOCS:
            copyfile(current / doc, root / doc)
        original = Path.cwd()
        try:
            os.chdir(root)
            cost_preflight(Path("."), PLAN, "3090", RECEIPT)
        finally:
            os.chdir(original)
        save(root / DIAG / "registration.json", diagnostic(root, False))
        save(root / MANIFEST, inventory(root))
        with tarfile.open(output, "x:gz", compresslevel=3) as stream:
            for name in sorted(read(root / MANIFEST).keys() | {MANIFEST}):
                stream.add(root / name, arcname=name)
    with output.with_suffix(output.suffix + ".sha256").open("x", encoding="ascii") as out:
        out.write(f"{digest(output)}  {output.name}\n")


def verify(root):
    for name, pin in read(root / MANIFEST).items():
        require(digest(root / name) == pin, f"Restored member changed: {name}")
    require(pins() == read(root / "STAGE_L_MANIFEST.json"), "Pinned Stage L source changed")
    cost_preflight(root, root / PLAN, "3090", root / RECEIPT)
    diagnostic(root)
    print("Independent sparse registration verified: 8 batches / 32 slots")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    builder = sub.add_parser("build")
    for name in ("source_archive", "inputs", "overlay", "diag_archive", "output"):
        builder.add_argument(name, type=Path)
    sub.add_parser("verify")
    args = vars(cli.parse_args())
    if args.pop("action") == "build":
        build(**args)
    else:
        verify(Path("."))

