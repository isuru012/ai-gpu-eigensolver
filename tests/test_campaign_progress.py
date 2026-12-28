import json
from pathlib import Path
import time

from ai_lobpcg.pilot_adapter import campaign_progress as monitor


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_progress_reads_live_job_without_changing_ledger(tmp_path):
    root = tmp_path / "main"
    pilot = tmp_path / "accounts"
    temp = tmp_path / "temp"
    arm = root / "pair-01/A"
    for label in "AB":
        (root / "pair-01" / label).mkdir(parents=True)
        (root / "pair-01" / label / "intent-001.json").touch()
        dump(pilot / f"LobAgent{label}/main-pair-01-001/transcript/model.json",
             {"outcome": 0, "elapsed_seconds": 20})
    (arm / "evaluation-intent-001").touch()
    dump(arm / "intake-001/solver.py", "same")
    job = temp / "lobpcg-worker-test"
    dump(job / "solver.py", "same")
    planned = [dict(id=str(index), case="fashion4096", seed=71, repeat=index,
                    phase="warmup" if index == 0 else "measurement") for index in range(24)]
    dump(job / "worker.json", {"jobs": planned, "device": "cuda"})
    (job / "GO").touch()
    raw = job / "worker-rows.jsonl"
    raw.write_text('{"id":"0","status":"RETURNED","solver_seconds":0.123}\n{"id":', encoding="utf-8")
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    status, events = monitor.reader(root, pilot, temp, time.time() - 10)
    assert "Pair 1/3" in status and "Round 1/10" in status and "0/60" in status
    assert "1/24" in status and "seed=71" in status and "measurement repeat=1" in status
    assert any("warmup" in row and "0.123s" in row for row in events)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == snapshot


def test_corrupt_or_partial_rows_are_not_counted(tmp_path):
    path = tmp_path / "worker-rows.jsonl"
    path.write_bytes(b"\x00" * 128)
    assert monitor.rows(path) == []
