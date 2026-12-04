from __future__ import annotations

from scripts.build_phase_d_yolo_indoor_pilot import select_family_round_robin


def test_family_round_robin_is_deterministic_and_spreads_first_round() -> None:
    rows = [
        {"family": family, "sha256": f"{family}{index}", "file_name": f"{family}_{index}.jpg"}
        for family in ("a", "b", "c") for index in range(3)
    ]
    first = select_family_round_robin(rows, 6, "salt")
    second = select_family_round_robin(list(reversed(rows)), 6, "salt")
    assert first == second
    assert len({row["family"] for row in first[:3]}) == 3


def test_family_round_robin_rejects_insufficient_rows() -> None:
    rows = [{"family": "a", "sha256": "1", "file_name": "a.jpg"}]
    try:
        select_family_round_robin(rows, 2, "salt")
    except ValueError as exc:
        assert "only 1 available" in str(exc)
    else:
        raise AssertionError("expected insufficient-row failure")
