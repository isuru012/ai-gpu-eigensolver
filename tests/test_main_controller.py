import json

from ai_lobpcg.pilot_adapter import main_controller as controller
from ai_lobpcg.pilot_adapter import main_registration as registry


def fixture(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    baseline = tmp_path / "baseline"
    (baseline / "local").mkdir(parents=True)
    registry.atomic(baseline / "local/jobs.json", [
        {"id": "case-71-0", "case": "case", "phase": "measurement", "repeat": 0, "seed": 71}
    ])
    registry.atomic(root / "registration.json", {
        "schedule": registry.schedule(), "protocol": {"proposal_seconds": 900, "gpu_seconds": 1800}
    })
    return root, baseline


def test_interrupted_worker_and_generation_are_consumed_without_replay(tmp_path):
    root, baseline = fixture(tmp_path)
    for arm in ("A", "B"):
        registry.reserve_proposal(root, "pair-01", 1, arm)
    run = root / "pair-01/A"
    prior = run / "proposal-001"
    prior.mkdir()
    (prior / "partial.json").write_text("{}")
    controller.consume_without_gpu(root, "pair-01", 1, "A", run / "intake", baseline, "GENERATION_INTERRUPTED")
    assert (run / "interrupted-001/partial.json").read_text() == "{}"
    assert registry.read_json(prior / "summary.json")["elapsed_seconds"] == 900
    assert controller.next_stage(root)["arm"] == "B"
    controller.consume_without_gpu(root, "pair-01", 1, "B", run / "missing", baseline, "GENERATION_INTERRUPTED")
    assert controller.next_stage(root)["slot"] == 2
    release = registry.read_json(root / "pair-01/release-001.json")
    assert release["A"]["attempts"][0]["status"] == "NOT_RUN"
    assert "validation" not in release["A"]["attempts"][0]
    assert release["B"]["attempts"][0]["validation"] is None


def test_controller_reaches_final_only_after_all_six_nominations(tmp_path):
    root, baseline = fixture(tmp_path)
    count = 0
    while True:
        step = controller.next_stage(root)
        if step["action"] == "generate":
            registry.reserve_proposal(root, step["pair"], step["slot"], step["arm"])
            count += 1
        elif step["action"] == "submit":
            controller.consume_without_gpu(root, step["pair"], step["slot"], step["arm"],
                                           root / "missing", baseline, "MOCK_NOT_RUN")
        elif step["action"] == "nominate":
            source = controller.VENDOR / "solver.py"
            registry.atomic(root / step["key"] / "nomination.json", {
                "slot": "baseline", "solver": str(source), "sha256": controller.digest(source)
            })
        else:
            break
    assert count == 60
    assert step["action"] == "final"
    assert step["key"] == "baseline"
    assert len(json.loads((root / "frozen-nominations.json").read_text())) == 6
    finals = []
    while step["action"] == "final":
        from pathlib import Path
        output = Path(step["output"])
        output.mkdir(parents=True)
        registry.atomic(output / "manifest.json", {})
        finals.append(step["key"])
        step = controller.next_stage(root)
    assert step["action"] == "complete"
    assert len(finals) == 7 and len(set(finals)) == 7


import pytest


@pytest.mark.parametrize("canary", [False, True])
def test_exact_main_adapter_applies_mxc_and_tracker_note(tmp_path, monkeypatch, canary):
    from types import SimpleNamespace
    from ai_lobpcg.pilot_adapter import propose_main

    agent = tmp_path / "LobAgentA"
    (agent / "codex-home").mkdir(parents=True)
    (agent / "prior-trajectory").mkdir()
    if canary:
        (agent / "codex-home/auth.json").touch()
        (agent / "slot-001").mkdir()
        (agent / "slot-001/solver.py").touch()
    start = agent / "parent.py"
    start.write_text("pass\n")
    workspace = agent / "active"
    monkeypatch.setenv("USERNAME", "LobAgentA")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-private-token")
    monkeypatch.setattr(propose_main.subprocess, "check_output", lambda *a, **kw: "codex-cli 0.172.0")
    observed = []

    def run(argv, **kwargs):
        observed.append((argv, kwargs))
        if "sandbox" in argv:
            return SimpleNamespace(stderr="", returncode=0)
        if "exec" not in argv:
            return SimpleNamespace(stdout="[]", returncode=0)
        if canary:
            (workspace / "solver.py").write_text("canary_value = 23\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(propose_main.subprocess, "run", run)
    args = [str(workspace), "--start", str(start), "--model", "gpt-6.2-sol"]
    propose_main.main(args + (["--canary"] if canary else []), tmp_path)
    argv, options = observed[-1]
    assert 'windows.sandbox="mxc"' in argv and "--ephemeral" in argv
    profile = next(item for item in argv if item.startswith("permissions.pilot="))
    assert "prior-trajectory" in profile and "network={enabled=false}" in profile
    assert "OPENAI_API_KEY" not in options["env"]
    if canary:
        assert (workspace / "canary-pass.txt").is_file()
        assert (workspace / "transcript/access-receipt.json").is_file()
    else:
        assert b"always supplies a non-null tracker" in options["input"]
        assert (workspace / "solver.py").read_bytes() == start.read_bytes()


def test_historical_main_identity_only_rebinds_reviewed_git_delta(monkeypatch):
    from copy import deepcopy
    import pytest
    from ai_lobpcg.pilot_adapter import verify

    old = {"git": "past", "sources": {"solver": "pinned"}}
    new = dict(old, git="current")
    certificate = "28d7eee0290fc9b4e5e7aeae9399dac83ea68962b0dbf8fb1e39134af5c0a93f"
    monkeypatch.setattr(verify.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *args, **kwargs: "ai_lobpcg/Invoke-MainCampaign.ps1\n")
    verify.require_main_identity(old, new, certificate)
    changed = deepcopy(new)
    changed["sources"]["solver"] = "different"
    with pytest.raises(ValueError):
        verify.require_main_identity(old, changed, certificate)
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *args, **kwargs: "ai_lobpcg/broker.py\n")
    with pytest.raises(ValueError, match="allowlist"):
        verify.require_main_identity(old, new, certificate)
