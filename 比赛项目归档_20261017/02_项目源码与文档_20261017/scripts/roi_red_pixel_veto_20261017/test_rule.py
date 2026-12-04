"""CPU-only meaningful numerical, color, and damaged-progress checks."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("roi_red_veto_test_module", Path(__file__).with_name("run.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def logits_and_score(value=1.0):
    logits = [-4.0] * 21
    logits[3] = value
    return logits, 1 / (1 + math.exp(-value))


def test_first_argmax_tie_and_threshold_boundary():
    logits, score = logits_and_score()
    logits[5] = logits[3]
    r.verify_scoring(logits, 3, score, score)
    with pytest.raises(ValueError):
        r.verify_scoring(logits, 5, score, score)
    z = math.log(0.55 / 0.45)
    logits, score = logits_and_score(z)
    assert int(score >= 0.55) == 1
    with pytest.raises(ValueError):
        r.verify_scoring(logits, 3, score, 0.55 - 1e-8)


def test_score_tolerance_not_relaxed():
    logits, score = logits_and_score()
    r.verify_scoring(logits, 3, score, score + 9.9e-7)
    with pytest.raises(ValueError):
        r.verify_scoring(logits, 3, score, score + 1.01e-6)
    with pytest.raises(ValueError):
        r.verify_scoring(logits[:-1], 3, score, score)
    logits[8] = float("nan")
    with pytest.raises(ValueError):
        r.verify_scoring(logits, 3, score, score)


def test_local_color_does_not_use_background_red():
    array = np.zeros((20, 40, 3), dtype=np.uint8)
    array[3, 30] = [255, 0, 0]
    image = Image.fromarray(array)
    assert r.red_count(image) == 1
    assert r.red_count(image, (0, 0, 20, 20)) == 0
    assert r.red_count(image, (20, 0, 40, 20)) == 1
    with pytest.raises(ValueError):
        r.red_count(image, (0, 0, 41, 20))


def test_whole_zero_implies_each_view_zero():
    image = Image.new("RGB", (37, 101), (20, 70, 100))
    assert r.red_count(image) == 0
    assert all(r.red_count(image, b) == 0 for b in r.views(*image.size))
    assert len(r.views(*image.size)) == 21
    assert r.views(*image.size)[0] == (0, 0, 37, 101)


def test_strict_json_and_integer_labels():
    for value in (True, 0.0, 1.0, "1"):
        with pytest.raises(ValueError):
            r.validate_labels({"x.jpg": value}, ["x.jpg"])
    for raw in ('{"x":0,"x":1}', '{"x":NaN}'):
        with pytest.raises(ValueError):
            r.parse_json(raw)


def test_progress_recovery_and_rejects_damage(tmp_path):
    logits, score = logits_and_score()
    binding = {"p": "frozen"}
    row = {"file_name": "x.jpg", "image_sha256": "a"*64, "width": 40, "height": 20,
           "old_score": score, "replay_score": score, "abs_difference": 0.0,
           "view_logits": logits, "max_index": 3, "view_box": list(r.views(40, 20)[3]),
           "roi_red_pixels": 0, "candidate_label": 0}
    item = {"binding_sha256": r.digest(binding), "row_sha256": r.digest(row), "row": row}
    path = tmp_path / "progress.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    args = (path, binding, ["x.jpg"], {"x.jpg": {"sha256": "a"*64}},
            {"x.jpg": {"old_visual_score": str(score)}})
    assert r.validate_progress(*args)["x.jpg"] == row
    path.write_text(json.dumps(item) + "\n{", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt progress"):
        r.validate_progress(*args)
    path.write_text(json.dumps(item) + "\n" + json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt progress"):
        r.validate_progress(*args)
    row["candidate_label"] = 1
    item["row_sha256"] = r.digest(row)
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Progress label"):
        r.validate_progress(*args)


def test_completed_output_reuse_rejects_partial_and_artifact_damage(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    progress = out / "view_progress_20261017.jsonl"
    progress.write_text("valid progress", encoding="utf-8")
    dest = out / "finalized_20261017"
    dest.mkdir()
    binding = {"source": "frozen"}
    with pytest.raises(FileNotFoundError):
        r.verify_completed(out, dest, binding)
    name = "V_official_T055_ROI_RED_VETO_20261017.json"
    artifact = dest / name
    artifact.write_text('{"x.jpg":0}', encoding="utf-8")
    receipt = {"pass": True, "binding": binding, "progress_sha256": r.sha(progress),
               "artifacts": {name: {"sha256": r.sha(artifact), "bytes": artifact.stat().st_size}}}
    path = dest / "execution_receipt_20261017.json"
    r.write(path, receipt)
    assert r.verify_completed(out, dest, binding) == receipt
    artifact.write_text('{"x.jpg":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="artifact damaged"):
        r.verify_completed(out, dest, binding)
    fresh = out / "finalized_recovery_20261017"
    assert r.final_directory(out, fresh) == fresh
    with pytest.raises(ValueError):
        r.final_directory(out, tmp_path / "outside")


def test_smoke_receipt_rechecks_real_rows_and_members(monkeypatch):
    selected = [(f"{i}.jpg", "a"*64) for i in range(12)]
    logits, score = logits_and_score()
    rows = [{"file_name": name, "image_sha256": h, "old_score": score,
             "replay_score": score, "view_logits": list(logits), "max_index": 3,
             "width": 40, "height": 20, "view_box": list(r.views(40,20)[3])}
            for name, h in selected]
    binding = {"p": 1}
    receipt = {"pass": True, "binding": binding, "binding_sha256": r.digest(binding),
               "count": 12, "records": rows}
    monkeypatch.setattr(r, "read", lambda **_: {"shards": [{"members": selected}]})
    monkeypatch.setattr(r, "table", lambda _: {n: {"old_visual_score": str(score)} for n, _ in selected})
    p = {"smoke_plan": {}, "smoke_scores": {}}
    r.validate_smoke(p, receipt, binding)
    receipt["records"][1]["file_name"] = "wrong.jpg"
    with pytest.raises(ValueError, match="members mismatch"):
        r.validate_smoke(p, receipt, binding)
    receipt["records"][1]["file_name"] = "1.jpg"
    receipt["records"][1]["view_logits"][3] += 1
    with pytest.raises(ValueError, match="argmax/score"):
        r.validate_smoke(p, receipt, binding)
