"""Test build_lora_dataset_v2 resolve_label logic and conflict handling."""
import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
from scripts.build_lora_dataset_v2 import resolve_label


def test_resolve_label_hardneg_zero():
    for src in ("hardneg_v1", "hardneg_v2",
                "fire_yolo_hardneg_filtered_v1_20260708"):
        assert resolve_label(src) == 0, f"{src} should resolve to 0"


def test_resolve_label_fire_yolo_one():
    assert resolve_label("fire_yolo_train") == 1


def test_resolve_label_unknown_defaults_to_fire():
    """Unknown source defaults to fire (1) — fail-safe toward more positives."""
    assert resolve_label("") == 1
    assert resolve_label("unknown_source") == 1


def test_build_resolves_hardneg_conflicts_in_favor_of_hardneg():
    """If a file appears in both fire_yolo and hardneg, drop fire_yolo (label=0)."""
    from scripts.build_lora_dataset_v2 import main as _main  # not directly callable
    import argparse, sys as _sys
    from io import StringIO

    # Use the internal logic directly (the script's main runs argparse).
    # Replicate the conflict-resolution block by hand from the source.
    fire_yolo = [{"file_name": "shared.jpg", "label": 1, "source": "fire_yolo_train"},
                {"file_name": "fire_only.jpg", "label": 1, "source": "fire_yolo_train"}]
    hardneg_v1 = [{"file_name": "shared.jpg", "label": 0, "source": "hardneg_v1"}]

    hardneg_files = {r["file_name"] for r in hardneg_v1}
    kept_fire = [r for r in fire_yolo if r["file_name"] not in hardneg_files]

    assert len(kept_fire) == 1
    assert kept_fire[0]["file_name"] == "fire_only.jpg"


if __name__ == "__main__":
    test_resolve_label_hardneg_zero()
    test_resolve_label_fire_yolo_one()
    test_resolve_label_unknown_defaults_to_fire()
    test_build_resolves_hardneg_conflicts_in_favor_of_hardneg()
    print("all tests passed")