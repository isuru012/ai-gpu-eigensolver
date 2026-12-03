from collections import Counter

import pytest

from ai_lobpcg.pilot_adapter import main_registration as main


def test_schedule_balances_start_order_in_each_pair():
    order = main.schedule()
    assert len(order) == 30
    for pair in ("pair-01", "pair-02", "pair-03"):
        rows = [row for row in order if row["pair"] == pair]
        assert [row["slot"] for row in rows] == list(range(1, 11))
        assert Counter(row["order"][0] for row in rows) == {"A": 5, "B": 5}
        assert all(a["order"] != b["order"] for a, b in zip(rows, rows[1:]))


def test_feedback_gate_rejects_private_fields_and_unregistered_round(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "verify_manifest", lambda _: None)
    monkeypatch.setattr(main, "read_json", lambda _: {"build": "OK", "attempts": [], "valid": False})
    with pytest.raises(ValueError, match="allowlist"):
        main.verify_round(tmp_path, "pair-01", 1)
    with pytest.raises(ValueError, match="Unregistered"):
        main.verify_round(tmp_path, "pair-03", 11)


def test_holdout_freeze_requires_all_nominations(tmp_path):
    with pytest.raises(FileNotFoundError):
        main.freeze_nominations(tmp_path)
    assert not (tmp_path / "frozen-nominations.json").exists()


def test_reservation_fails_closed_after_interruption(tmp_path):
    main.atomic(tmp_path / "registration.json", {"schedule": main.schedule()})
    main.reserve_proposal(tmp_path, "pair-01", 1, "A")
    main.reserve_proposal(tmp_path, "pair-01", 1, "B")
    with pytest.raises(FileExistsError):
        main.reserve_proposal(tmp_path, "pair-01", 1, "A")
    with pytest.raises(ValueError, match="earlier balanced round"):
        main.reserve_proposal(tmp_path, "pair-01", 2, "A")
