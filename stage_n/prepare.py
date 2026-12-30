"""Stage N fresh fixture preparation, keep the holdout opaque until freeze."""
from pathlib import Path
import tarfile
import tempfile

import numpy as np
from stage_k.common import ROOT, digest, inventory, read, require, save
from stage_l.design import FROZEN
from stage_m.fixtures import generate
from stage_n.design import DEV,HOLDOUT,MENU,schedule,deterministic
from stage_j_execution import proposal


def sources():
    from stage_m.run import sources as m_sources
    paths = [
        "stage_n/design.py","stage_n/prepare.py","stage_n/controller.py","stage_n/live.py",
        "stage_n/worker.py","stage_n/Start.ps1","stage_j_execution/Start.ps1",
        "stage_j_execution/proposal.py","stage_j_execution/ProposalClient.ps1",
        "stage_j_execution/dispatch.py","stage_j_execution/live.py",
        "phase3_transfer/broker.py","phase3_profile/trace.py","ai_lobpcg/worker.py",
        "ai_lobpcg/restricted.py","ai_lobpcg/Start-ResearchSession.ps1",
        "STAGE_N_READINESS_AND_RUNBOOK.md",
    ]
    return {**m_sources(), **{p:digest(ROOT/p) for p in paths}}


def fixture(folder,recipe):
    generate(folder,*recipe[1:])
    if (folder/"matrix.npy").exists():
        matrix=np.load(folder/"matrix.npy",mmap_mode="r",allow_pickle=False)
        np.savez(folder/"a.npz",matrix=matrix)
        del matrix
        (folder/"matrix.npy").unlink()
        (folder/"manifest.json").unlink()
        save(folder/"manifest.json",inventory(folder))
    return digest(folder/"manifest.json")


def prepare(root, frozen):
    from shutil import copyfile
    from ai_lobpcg.restricted import validator_fingerprints
    require(digest(frozen)==FROZEN["local"],"Frozen K-local identity")
    root.mkdir()
    (root/"development").mkdir()
    copyfile(frozen,root/"K-local.json")
    dev={r[0]:fixture(root/"development"/r[0],r) for block in DEV for r in block}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder=Path(tmp)/"holdout"
        folder.mkdir()
        held={r[0]:fixture(folder/r[0],r) for r in HOLDOUT}
        with tarfile.open(root/"holdout.tar","x:") as archive:
            archive.add(folder,arcname="holdout")
    record=dict(schedule=schedule(),menu=MENU,deterministic=deterministic(),development=dev,
        holdout=held,commitment=digest(root/"holdout.tar"),k_local=FROZEN["local"],
        sources=sources(),validators=validator_fingerprints(ROOT),
        model=proposal.MODEL,effort=proposal.EFFORT,timeout=proposal.TIMEOUT)
    save(root/"design.json",record)
    save(root/"commitment.json",dict(design=digest(root/"design.json"),holdout=record["commitment"]))
