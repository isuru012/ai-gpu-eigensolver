"""Preserve an interrupted worker and register its unscored disposition."""
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import audit

h=audit.h
ROOT=audit.ROOT
PIN=audit.PIN
EVIDENCE=h.gap.PRIVATE/"phase3-stage-j-v3-interruption-evidence"
PINFILE=Path(__file__).parent/"registration.json"
SCRATCH_FILES=("environment.json","expected-account.txt","GO","WAIT_FOR_GO","screen.jsonl","solver.py",
               "stderr.txt","stdout.txt","trusted-process.json","worker-rows.jsonl","worker.json","worker.pid",
               "x.npy","call-0.npz","call-1.npz","call-2.npz","call-3.npz")


def preserve():
    old=h.read(ROOT/"registration.json")
    audit.forensic(old)
    pid=int((audit.SCRATCH/"worker.pid").read_text(encoding="ascii"))
    # A trusted exit is absent. Check that the recorded process is no longer present.
    result=subprocess.run(["powershell.exe","-NoProfile","-Command",
        f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{exit 1}}"],check=False)
    h.require(result.returncode==0,"Recorded process still present or PID verification failed")
    h.require(not EVIDENCE.exists(),"Interruption evidence already archived")
    with tempfile.TemporaryDirectory(prefix="stage-j-interruption-",dir=EVIDENCE.parent) as nonce:
        work=Path(nonce)/"evidence"
        work.mkdir()
        for name in SCRATCH_FILES:
            source=audit.SCRATCH/name
            shutil.copyfile(source,work/name)
            h.require(h.digest(source)==h.digest(work/name),"Scratch copy differs")
        shutil.copyfile(audit.OUT/"interrupted_forensic.csv",work/"cpu-forensics.csv")
        shutil.copyfile(ROOT/"evaluations"/audit.INCOMPLETE/"reservation.json",work/"reservation.json")
        h.save(work/"disposition.json",dict(batch=audit.INCOMPLETE,parent=PIN,executed_calls=4,
                   disposition="interrupted_archive_unscored",missing=["post-run integrity","broker exit"],
                   corrupted=["environment.json","trusted-process.json"],operator_sha256=h.digest(audit.SCRATCH/"a.npz"),
                   scratch=str(audit.SCRATCH)))
        h.save(work/"manifest.json",h.seal(work))
        work.rename(EVIDENCE)


def evidence(current):
    """Build a prospective operational pin while preserving the scientific pin."""
    old_file=audit.live.HERE/"dispatch-recovery.json"
    h.require(h.digest(old_file)==h.digest(ROOT/"registration.json")==PIN,"Original v3 registration")
    old=h.read(old_file)
    permitted=("live.py","Start.ps1")
    amended={}
    for name in permitted:
        key=str((audit.live.HERE/name).relative_to(h.REPO))
        h.require(h.digest(audit.live.HERE/"history"/(name+".v3.txt"))==old["sources"][key],"Prior v3 source proof")
        amended[key]=current["sources"][key]
    h.require(current=={**old,"sources":{**old["sources"],**amended}},"Unapproved Stage J identity change")
    folders=list((ROOT/"evaluations").iterdir())
    h.require(len(folders)==13,"Unexpected number of v3 evaluations")
    evaluations={}
    for folder in folders:
        if folder.name==audit.INCOMPLETE:
            h.require(set(h.seal(folder))=={"reservation.json"},"Interrupted reservation changed")
            evaluations[folder.name]=h.digest(folder/"reservation.json")
        else:
            h.require(h.read(folder/"manifest.json")==h.seal(folder),"Prior sealed evaluation drift")
            evaluations[folder.name]=h.digest(folder/"manifest.json")
    slots=list((ROOT/"development").glob("t*-r*-*"))
    h.require(len(slots)==8,"Unexpected v3 slot count")
    for n,job in enumerate(audit.live.e.schedule()[:8]):
        slot=ROOT/"development"/f"t{job['trajectory']}-r{job['round']}-{job['arm']}"
        if n<7:
            audit.slot_record(slot,job)
        else:
            h.require(set(h.seal(slot))=={"reservation.json","proposal.json"}
                      and h.read(slot/"reservation.json")==job,"Open slot changed")
    h.require(h.read(EVIDENCE/"manifest.json")==h.seal(EVIDENCE)
              and h.digest(EVIDENCE/"reservation.json")==evaluations[audit.INCOMPLETE],"Archive evidence manifest")
    return dict(parent=PIN,amended_sources=amended,scratch_manifest=h.digest(EVIDENCE/"manifest.json"),
                interrupted_batch=audit.INCOMPLETE,executed_unscored=4,sealed_calls=72,sealed_slots=7,
                startup_evaluations=evaluations,startup_slots={p.name:h.seal(p) for p in slots},
                proposal_receipts={p.name:h.seal(p) for p in (ROOT/"proposals").iterdir() if p.is_dir()},
                sources={str(p.relative_to(h.REPO)):h.digest(p) for p in [Path(__file__),Path(audit.__file__),
                         h.REPO/"STAGE_J_INCOMPLETE_BATCH_RECOVERY.md"]})


def register(current):
    h.require(not PINFILE.exists(),"Reconciliation already registered")
    with h.lock(ROOT/"session.lock"):
        audit.forensic(h.read(ROOT/"registration.json"))
        preserve()
        h.save(PINFILE,evidence(current))
    print(h.digest(PINFILE))


def check(current):
    amendment=h.read(PINFILE)
    old_file=audit.live.HERE/"dispatch-recovery.json"
    old=h.read(old_file)
    h.require(h.digest(old_file)==h.digest(ROOT/"registration.json")==PIN and amendment["parent"]==PIN
              and current=={**old,"sources":{**old["sources"],**amendment["amended_sources"]}}
              and all(current["sources"][k]==v for k,v in amendment["amended_sources"].items())
              and all(h.digest(h.REPO/k)==v for k,v in amendment["sources"].items()),"Reconciliation identity")
    h.require(h.digest(EVIDENCE/"manifest.json")==amendment["scratch_manifest"]
              and h.read(EVIDENCE/"manifest.json")==h.seal(EVIDENCE),"Forensic archive drift")
    for name,pin in amendment["startup_evaluations"].items():
        folder=ROOT/"evaluations"/name
        if name==audit.INCOMPLETE:
            h.require(set(h.seal(folder))=={"reservation.json"} and h.digest(folder/"reservation.json")==pin,
                      "Interrupted reservation drift")
        else:
            h.require(h.digest(folder/"manifest.json")==pin and h.read(folder/"manifest.json")==h.seal(folder),
                      "Sealed batch drift")
    for name,files in amendment["startup_slots"].items():
        actual=h.seal(ROOT/"development"/name)
        h.require(all(actual.get(k)==v for k,v in files.items()),"Prior slot drift")
    for name,files in amendment["proposal_receipts"].items():
        h.require(h.seal(ROOT/"proposals"/name)==files,"Prior proposal drift")
    return amendment


def unscored_rows():
    """Controller terminal rows contain no imputed timing or numerical values."""
    return [dict(id=f"call-{i}",status="INTERRUPTED",valid=False,solver_seconds=None,total_seconds=None,
                 valid_seconds=None,reason="incomplete_archive") for i in (1,2,3)]
