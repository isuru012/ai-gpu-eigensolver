import pytest

from ai_lobpcg import verify_worker


class Distribution:
    def __init__(self, name, version):
        self.metadata = {"Name": name}
        self.version = version


def test_worker_inventory_ignores_direct_wheel_display(monkeypatch, tmp_path):
    pins = tmp_path / "pins.txt"
    pins.write_text("typing_extensions==4.16.0\n", encoding="ascii")
    monkeypatch.setattr(verify_worker.metadata, "distributions", lambda: [
        Distribution("Torch", "2.11.0+cu126"),
        Distribution("typing-extensions", "4.16.0"),
    ])
    assert verify_worker.inventory(pins) == 2


def test_worker_inventory_rejects_wrong_build(monkeypatch, tmp_path):
    pins = tmp_path / "pins.txt"
    pins.write_text("", encoding="ascii")
    monkeypatch.setattr(verify_worker.metadata, "distributions", lambda: [
        Distribution("torch", "2.11.0"),
    ])
    with pytest.raises(SystemExit, match=r"2\.11\.0\+cu126"):
        verify_worker.inventory(pins)
