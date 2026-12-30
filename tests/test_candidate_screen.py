import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from ai_lobpcg.pilot_adapter.candidate_screen import screen
from ai_lobpcg.pilot_adapter import candidate_reviewer, candidate_screen


def test_only_identical_source_is_eligible(tmp_path):
    parent = tmp_path / "parent.py"
    trial = tmp_path / "trial.py"
    parent.write_text("result = A @ X\n")
    for source, expected in [
        ("result = A @ X\n", "UNCHANGED"),
        ("result = A @ X\n# note\n", "MANUAL_REVIEW"),
        ("result = cache\n", "MANUAL_REVIEW"),
        ("result = (\n", "MANUAL_REVIEW"),
    ]:
        trial.write_text(source)
        decision = screen(trial, parent)
        assert decision["disposition"] == expected
        assert (decision["candidate_sha256"] == decision["parent_sha256"]) == (expected == "UNCHANGED")


def test_flags_sensitive_changes_without_executing_source(tmp_path):
    parent = tmp_path / "parent.py"
    candidate = tmp_path / "candidate.py"
    sentinel = tmp_path / "sentinel"
    parent.write_text("tol = 1e-9\n")
    candidate.write_text(f"import os\nopen({str(sentinel)!r}, 'w')\ntol = 1e-7\n")
    decision = screen(candidate, parent)
    assert any("Import" in reason for reason in decision["reasons"])
    assert any("filesystem" in reason for reason in decision["reasons"])
    assert any("solver" in reason for reason in decision["reasons"])
    assert not sentinel.exists()


def test_screen_mode_requires_private_approval(tmp_path):
    powershell = shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell 7 unavailable")
    script = Path(__file__).resolve().parents[1] / "ai_lobpcg" / "Screen-CampaignReview.ps1"
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command",
         "& { . $env:SCREEN_TEST_SCRIPT; Assert-CampaignScreenApproval $env:SCREEN_TEST_CAMPAIGN }"],
        env={**os.environ, "SCREEN_TEST_SCRIPT": str(script), "SCREEN_TEST_CAMPAIGN": str(tmp_path)},
        timeout=30, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "has not been registered" in result.stderr


def test_exact_transformation_and_private_payload(tmp_path, monkeypatch):
    solver = Path(__file__).resolve().parents[1] / "ai_lobpcg" / "vendor" / "solver.py"
    source = solver.read_bytes()
    assert hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest() == candidate_screen.PARENT_SHA256 or (
        hashlib.sha256(source).hexdigest() == candidate_screen.PARENT_SHA256
    )
    monkeypatch.setattr(candidate_screen, "PARENT_SHA256", hashlib.sha256(source).hexdigest())
    utils = tmp_path / "utils.py"
    utils.write_text("def qform(A, S):\n    return bform(S, A, S)\n")
    monkeypatch.setattr(candidate_screen, "UTILS_SHA256", hashlib.sha256(utils.read_bytes()).hexdigest())
    candidate = tmp_path / "solver.py"
    expected = source.replace(candidate_screen.BEFORE, candidate_screen.AFTER)
    candidate.write_bytes(expected)
    assert screen(candidate, solver, utils)["disposition"] == "REVIEWER_ELIGIBLE"
    payload = candidate_reviewer.request_payload(solver, utils)
    assert payload["tools"] == [] and payload["tool_choice"] == "none" and not payload["store"]
    assert "previous_response_id" not in payload and str(tmp_path) not in json.dumps(payload)
    assert "_update_ortho" in payload["input"]
    unavailable = candidate_reviewer.review(candidate, solver, utils, "")
    assert unavailable["verdict"] == "unavailable"
    def simulated_review(argv, *, input, timeout, **kwargs):
        assert "fake-key" not in argv and timeout == candidate_reviewer.TIMEOUT
        assert json.loads(input)["key"] == "fake-key"
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({
            "verdict": "agree", "reason": "same operands", "usage": {"total_tokens": 50}
        }))

    monkeypatch.setattr(candidate_reviewer.subprocess, "run", simulated_review)
    agreement = candidate_reviewer.review(candidate, solver, utils, "fake-key")
    assert agreement["verdict"] == "agree"
    assert agreement["candidate_sha256"] == hashlib.sha256(expected).hexdigest()
    assert agreement["usage"] == {"total_tokens": 50}
    candidate.write_bytes(expected + b"\n# extra edit\n")
    assert screen(candidate, solver, utils)["disposition"] == "MANUAL_REVIEW"
    assert candidate_reviewer.review(candidate, solver, utils, "fake-key")["verdict"] == "not_called"
    candidate.write_bytes(expected)
    utils.write_text("different")
    assert screen(candidate, solver, utils)["disposition"] == "MANUAL_REVIEW"


@pytest.mark.parametrize("extra, verdict", [
    ([], "agree"),
    ([{"type": "function_call"}], "unavailable"),
])
def test_reviewer_accepts_only_tool_free_structured_verdict(extra, verdict):
    response = {
        "model": candidate_reviewer.MODEL, "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": '{"verdict":"agree","reason":"same operands"}'}]}] + extra,
        "usage": {"total_tokens": 49},
    }
    decision = candidate_reviewer.parse_response(response)
    assert decision["verdict"] == verdict
    assert decision["usage"] == {"total_tokens": 49}
    response["status"] = "incomplete"
    assert candidate_reviewer.parse_response(response)["verdict"] == "unavailable"
