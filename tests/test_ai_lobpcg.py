from pathlib import Path

import numpy as np
import pytest

from ai_lobpcg.broker import evaluate, feedback, manifest, verify_manifest
from ai_lobpcg.inputs import LIMITS_PATH, PACKAGE, VENDOR, stage_inputs
from gpu_baseline.common import read_json, write_json


def test_runtime_packet_is_invariant_to_private_correctness():
    row = dict(phase="measurement",case="grid",seed=71,repeat=1,status="RETURNED",
               solver_seconds=.2,total_seconds=.3,accepted=False,iterations=15,
               native_count=8,validation={"validation_status":"FAIL","residual":10},
               warnings=["private"],validation_error="private")
    passed = dict(row,accepted=True,iterations=10,validation={"validation_status":"PASS","residual":0})
    assert feedback("A",[row],"OK")==feedback("A",[passed],"OK")
    packet=feedback("A",[row],"OK")
    assert set(packet["attempts"][0])=={"case","seed","repeat","status","solver_seconds","total_seconds"}
    assert feedback("B",[row],"OK")!=feedback("B",[passed],"OK")


def test_invalid_build_is_archived_and_manifest_detects_tampering(tmp_path):
    invalid=tmp_path/"broken.py"
    invalid.write_text("def invalid(",encoding="utf-8")
    limits=read_json(LIMITS_PATH)["independent_validation"]
    out=tmp_path/"proposal"
    result,rows=evaluate(out,invalid,{},limits,"cpu",1)
    assert result["build"]=="COMPILE_ERROR" and result["valid"] is False and not rows
    write_json(out/"manifest.json",manifest(out))
    verify_manifest(out)
    (out/"solver.py").write_text("replacement",encoding="utf-8")
    with pytest.raises(ValueError,match="Manifest mismatch"):
        verify_manifest(out)


def test_worker_inputs_do_not_contain_references(tmp_path):
    cfg=read_json(PACKAGE/"protocol.json")
    cfg.update(seeds=[71],warmups=1,repeats=3)
    limits=read_json(LIMITS_PATH)["independent_validation"]
    jobs,private=stage_inputs(tmp_path,cfg,limits,cpu_fixture=True)
    assert len(jobs)==len(private)==4
    with np.load(tmp_path/jobs[0]["input"],allow_pickle=False) as data:
        assert data.files==["matrix"]
    assert len({j["initial_sha256"] for j in jobs})==1
    assert [j["phase"] for j in jobs]==["warmup","measurement","measurement","measurement"]
    assert VENDOR.joinpath("LICENSE").is_file()


def test_numerically_invalid_return_retains_runtime_in_a(tmp_path):
    code=tmp_path/"invalid.py"
    code.write_text("def lobpcg(A, X, k, **kw):\n"
                    "    return X.new_zeros(k), X[:, :k].clone()\n",encoding="utf-8")
    cfg=dict(seeds=[71],warmups=0,repeats=1)
    limits=read_json(LIMITS_PATH)["independent_validation"]
    result,rows=evaluate(tmp_path/"result",code,cfg,limits,"cpu",30)
    assert not result["valid"] and rows[0]["status"]=="RETURNED"
    assert rows[0]["validation"]["validation_status"]=="FAIL"
    assert feedback("A",rows,"OK")["attempts"][0]["solver_seconds"]>0


def test_rollback_preserves_prior_snapshot(tmp_path):
    from ai_lobpcg.broker import submit
    from types import SimpleNamespace

    code=tmp_path/"bad.py"
    code.write_text("def broken(",encoding="utf-8")
    limits=read_json(LIMITS_PATH)["independent_validation"]
    config=read_json(PACKAGE/"protocol.json")
    args=SimpleNamespace(device="cpu",baseline=None,condition="A",model="test",
                         parent=None,candidate=code,transcript=None)
    root=tmp_path/"session"
    submit(root,args,config,limits)
    first=root/"proposal-001"
    saved=(first/"solver.py").read_bytes()
    args.parent="proposal-001"
    code.write_text("def still_broken(",encoding="utf-8")
    submit(root,args,config,limits)
    second=root/"proposal-002"
    assert (first/"solver.py").read_bytes()==(second/"parent.py").read_bytes()==saved
    assert read_json(second/"proposal.json")["parent"]=="proposal-001"
    verify_manifest(first)
    verify_manifest(second)
