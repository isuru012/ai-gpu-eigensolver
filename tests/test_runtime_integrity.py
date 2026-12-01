import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from ai_lobpcg.runtime_integrity import digest, inventory, verify
from ai_lobpcg.worker import resolve_device, validate_result_device


def test_unindexed_cuda_resolves_to_current_device(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    expected = resolve_device("cuda")
    assert expected == torch.device("cuda:2")
    result = SimpleNamespace(device=torch.device("cuda:2"))
    validate_result_device(result, result, expected)


@pytest.mark.parametrize("request_name", ["cpu", "cuda:1"])
def test_explicit_device_does_not_query_current_cuda_device(monkeypatch, request_name):
    import torch

    def unexpected_query():
        pytest.fail("Explicit device must not query CUDA")

    monkeypatch.setattr(torch.cuda, "current_device", unexpected_query)
    assert resolve_device(request_name) == torch.device(request_name)


@pytest.mark.parametrize(
    "expected, values, vectors",
    [("cuda:0", "cuda:1", "cuda:0"),
     ("cuda:0", "cuda:0", "cuda:1"),
     ("cuda:0", "cpu", "cuda:0"),
     ("cpu", "cpu", "cuda:0")],
)
def test_result_device_requires_exact_match_for_both_tensors(expected, values, vectors):
    import torch

    with pytest.raises(ValueError, match="Unexpected result devices"):
        validate_result_device(
            SimpleNamespace(device=torch.device(values)),
            SimpleNamespace(device=torch.device(vectors)),
            torch.device(expected),
        )


def test_runtime_manifest_rejects_edit_and_new_file(tmp_path):
    code = tmp_path / "worker.py"
    code.write_text("approved", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    pin = tmp_path / "fingerprint.json"
    pin.write_text(json.dumps(inventory(tmp_path)), encoding="utf-8")
    sha = digest(pin)
    assert verify(tmp_path, sha) == sha
    (tmp_path / "persistent.py").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        verify(tmp_path, sha)


def test_runtime_rejects_rewritten_manifest_even_if_files_match(tmp_path):
    source = tmp_path / "module.py"
    source.write_text("original", encoding="utf-8")
    pin = tmp_path / "fingerprint.json"
    pin.write_text(json.dumps(inventory(tmp_path)), encoding="utf-8")
    sha = digest(pin)
    source.write_text("modified", encoding="utf-8")
    pin.write_text(json.dumps(inventory(tmp_path, pin.name)), encoding="utf-8")
    with pytest.raises(ValueError, match="researcher pin"):
        verify(tmp_path, sha)


def test_windows_launcher_uses_credentials_and_scrubs_parent_environment(tmp_path):
    powershell = shutil.which("powershell.exe")
    if not powershell:
        pytest.skip("Windows PowerShell is required")
    launcher = Path(__file__).resolve().parents[1] / "ai_lobpcg" / "Start-RestrictedWorker.ps1"
    runner = tmp_path / "check.ps1"
    runner.write_text(
        r"""
param($Launcher, $Root)
$ErrorActionPreference = 'Stop'
$env:RESEARCH_PRIVATE_TEST = 'synthetic-test-marker'
$env:PYTHONHASHSEED = '0'
function Get-Credential($UserName, $Message) {
    [pscustomobject]@{ UserName = $UserName }
}
function Start-Process {
    param($FilePath, $ArgumentList, $Credential, $WorkingDirectory,
          [switch]$PassThru, $WindowStyle, $RedirectStandardOutput, $RedirectStandardError,
          [switch]$UseNewEnvironment, [switch]$LoadUserProfile)
    if ($UseNewEnvironment -or $LoadUserProfile -or $Credential.UserName -ne '.\LobWorker') {
        throw 'Unexpected worker launch options'
    }
    if ($env:RESEARCH_PRIVATE_TEST -or $env:PYTHONHASHSEED -or !$env:SystemRoot -or
        $env:Path -ne [Environment]::GetFolderPath('System')) {
        throw 'Unexpected environment passed to worker'
    }
    if ($ArgumentList[0] -ne '-I' -or $ArgumentList[1] -ne '-B' -or $WindowStyle -ne 'Hidden') {
        throw 'Isolation flags missing'
    }
    $mock = [pscustomobject]@{ Id = 123; Handle = 1; ExitCode = 17 }
    $mock | Add-Member ScriptMethod WaitForExit {}
    $mock
}
& $Launcher -Python 'protected-python.exe' -Root $Root -Harness "$Root\worker.py" -Entry upstream -Worker '.\LobWorker'
exit $LASTEXITCODE
""",
        encoding="ascii",
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(runner), str(launcher), str(tmp_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 17, result.stderr
    assert (tmp_path / "worker.pid").read_text().strip() == "123"
