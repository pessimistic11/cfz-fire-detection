from scripts.school_selection.select_pilot import select


def test_select_pilot_does_not_propagate_truth():
    rows = [
        {"file_name": "a.jpg", "fold": "0", "true_label": "1", "seed20260721": "0.01", "seed20260722": "0.04", "seed20260723": "0.05"},
        {"file_name": "b.jpg", "fold": "1", "true_label": "0", "seed20260721": "0.90", "seed20260722": "0.90", "seed20260723": "0.90"},
    ]
    config = {
        "image_threshold": 0.03267567345,
        "routing": {"threshold_margin": 0.025, "seed_spread_min": 0.12, "small_box_area_ratio_max": 0.01},
    }
    result = select(rows, config, 1)
    assert result[0]["file_name"] == "a.jpg"
    assert "true_label" not in result[0]
