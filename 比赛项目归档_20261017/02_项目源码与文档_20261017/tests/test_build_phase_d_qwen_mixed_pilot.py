from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.build_phase_d_qwen_mixed_pilot import build_manifest


def test_build_manifest_has_frozen_membership_and_rate(tmp_path: Path) -> None:
    official = tmp_path / "official.jsonl"
    official_rows = [
        {"file_name": f"o{i}.jpg", "label": int(i < 691), "source": "official_train", "family": f"f{i % 5}"}
        for i in range(880)
    ]
    official.write_text("".join(json.dumps(row) + "\n" for row in official_rows), encoding="utf-8")
    indoor = tmp_path / "indoor.csv"
    with indoor.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "label", "family", "sha256"])
        writer.writeheader()
        for i in range(700):
            writer.writerow({"file_name": f"images/i{i}.jpg", "label": int(i < 500), "family": f"v{i % 20}", "sha256": f"s{i}"})

    summary = build_manifest(official, indoor, tmp_path / "out")

    assert summary["samples"] == 1392
    assert summary["positive"] == 1075
    assert summary["negative"] == 317
    assert summary["indoor_positive"] == 384
    assert summary["indoor_negative"] == 128
