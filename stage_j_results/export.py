"""Create or verify an allowlisted, researcher-private NVIDIA transfer package."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from stage_j_execution import live
from stage_j_execution.controller import slot_record
from stage_j_final import run

e,h=live.e,live.h


def json_bytes(value):
    return (json.dumps(value,indent=2,allow_nan=False)+"\n").encode("utf-8")


def hash_stream(stream):
    out=sha256()
    for block in iter(lambda:stream.read(4*1024*1024),b""):
        out.update(block)
    return out.hexdigest()


def audit_inputs(results, reg):
    root=live.ROOT
    terminal=h.read(root/"final-manifest.json")
    audited=h.read(results/"audit.json")
    dev=root/"development"
    freeze=h.read(dev/"nominations.json")
    nomination={(int(k[0]),k[2:]):v for k,v in freeze["nominees"].items()}
    h.require(audited["terminal_sha256"]==h.digest(root/"final-manifest.json") and
              audited["final_calls"]==84 and audited["final_batches"]==len(terminal["batches"])==21 and
              terminal["registration"]==reg["pin"] and terminal["holdout"]==reg["holdout"] and
              terminal["nominations"]==h.digest(dev/"nominations.json") and
              terminal["summary"]==h.digest(root/"final.json"),"Audited terminal identity")
    for name,pin in terminal["batches"].items():
        manifest=root/"evaluations"/name/"manifest.json"
        h.require(h.digest(manifest)==pin and h.read(manifest)==h.seal(manifest.parent),
                  "Final batch archive drift")
    nominations={}
    for (t,arm),slot in nomination.items():
        if slot=="M0":
            policy,pin=live.REF,None
        else:
            path=dev/f"t{t}-r{slot}-{arm}"
            policy=slot_record(path,dict(trajectory=t,round=slot,arm=arm))["config"]
            pin=h.digest(path/"manifest.json")
        nominations[f"{t}:{arm}"]=dict(slot=slot,policy=policy,manifest=pin)
    h.require(len(nominations)==6,"Six frozen identities required")
    e.released_holdout(e.HOLDOUT,reg["holdout"],nomination,freeze["slots"] and
                       [tuple(s) for s in freeze["slots"]])
    seal=h.read(e.HOLDOUT/"seal.json")
    files={f"released-holdout/{name}":e.HOLDOUT/name for name in ["seal.json",*seal["files"]]}
    matched_manifest=h.PREP/"manifest.json"
    h.require(h.digest(matched_manifest)=="e1e007be4d8fd3d9e73468ca11347ad516bc36d3f324ab45a0e7a105a30010a7",
              "Matched Stage H prepared-input manifest")
    for name,pin in h.read(matched_manifest).items():
        part=PurePosixPath(name)
        h.require(len(part.parts)==2 and all(x not in ("..","/") for x in part.parts),"Unsafe fixture path")
        source=h.PREP/name
        h.require(h.digest(source)==pin,"Matched fixture drift")
        files[f"phase3-stage-h-inputs-v1/{name}"]=source
    files["phase3-stage-h-inputs-v1/manifest.json"]=matched_manifest
    starts={}
    for t,seed in zip(e.TRAJECTORIES,h.read(e.DESIGN)["development_seeds"]):
        for case in e.DEVELOPMENT:
            folder=live.PRIOR_ROOT/"inputs"/f"t{t}-{case}"
            live.archive_inputs(folder,h.PREP/case,seed,h.CASES[case][0],True)
            key=f"stage-j-starts/t{t}-{case}/x.npy"
            files[key]=folder/"x.npy"
            starts[key]=dict(seed=seed,matched_case=case,manifest_sha256=h.digest(folder/"manifest.json"))
    bundle=dict(format=1,registration=reg["pin"],freeze=terminal["nominations"],final=terminal["summary"],
                holdout_commitment=reg["holdout"],nominations=nominations,
                costs={case:reg["costs"][case] for case in e.DEVELOPMENT},
                baselines={**dict(live.CONTROLS),"size":{"family":"size"}},
                development_seeds=h.read(e.DESIGN)["development_seeds"])
    provenance=dict(final_manifest=audited["terminal_sha256"],final_continuation=h.digest(run.PIN),
                    upstream_source=h.read(h.REPO/"ai_lobpcg/vendor/source.json"),
                    payload_renderer_sha256=h.digest(h.REPO/"stage_j_execution/dispatch.py"),
                    renderer_core_sha256=h.digest(h.REPO/"stage_j_holdout/payload.py"),
                    runtime=reg["runtime"],validators=reg["validators"],limits=reg["limits"],
                    design=reg["design"],calibration_origin="Unchanged NVIDIA Stage J registration costs",
                    original_matched_inputs_sha256=h.digest(matched_manifest),starts=starts,
                    stage_j_budget=dict(warmups=1,measured=3,maximum_iterations=900,k=8,block=13,
                                        dtype="float64",method="ortho"),
                    released_holdout_field_map={"initial":"x.npy","basis":"reference.npz:vectors",
                                                "values":"reference.npz:values"},
                    holdout_usage="Researcher only. Separate AMD holdout registration required.")
    return files,{"stage-j-frozen.json":json_bytes(bundle),"provenance.json":json_bytes(provenance)}


def text_member(tar,name,data):
    entry=tarfile.TarInfo(name)
    entry.mode=0o600
    entry.size=len(data)
    tar.addfile(entry,io.BytesIO(data))


def verify(archive):
    checksum=archive.with_suffix(archive.suffix+".sha256")
    if checksum.exists():
        expected,name=checksum.read_text(encoding="ascii").strip().split(maxsplit=1)
        h.require(name==archive.name and h.digest(archive)==expected,"Outer archive checksum mismatch")
    with tarfile.open(archive,"r:") as tar:
        names=tar.getnames()
        h.require(len(names)==len(set(names)) and all(member.isfile() for member in tar.getmembers()),
                  "Archive member identity")
        manifest=json.load(tar.extractfile("MANIFEST.json"))
        h.require(set(names)==set(manifest)|{"MANIFEST.json"} and all(
            not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts for name in names),
            "Export inventory")
        for name,pin in manifest.items():
            with tar.extractfile(name) as stream:
                h.require(hash_stream(stream)==pin,f"Archive member failed: {name}")
        print(f"{len(manifest)} members independently hash-verified")
    return h.digest(archive)


def build(results, archive):
    reg=live.committed()
    files,compact=audit_inputs(results,reg)
    manifest={**{name:h.digest(path) for name,path in sorted(files.items())},
              **{name:sha256(data).hexdigest() for name,data in compact.items()}}
    h.require(not archive.exists() and not archive.with_suffix(archive.suffix+".sha256").exists(),
              "Use a new export path")
    with tarfile.open(archive,"x:") as tar:
        for name,path in sorted(files.items()):
            entry=tarfile.TarInfo(name)
            entry.mode=0o600
            entry.size=path.stat().st_size
            with path.open("rb") as stream:
                tar.addfile(entry,stream)
        for name,data in compact.items():
            text_member(tar,name,data)
        text_member(tar,"MANIFEST.json",json_bytes(manifest))
    outer=verify(archive)
    with archive.with_suffix(archive.suffix+".sha256").open("x",encoding="ascii") as stream:
        stream.write(f"{outer}  {archive.name}\n")
    print(outer,archive,archive.stat().st_size,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("archive",type=Path)
    cli.add_argument("--results",type=Path)
    args=cli.parse_args()
    if args.results:
        build(args.results,args.archive)
    else:
        print(verify(args.archive))
