"""CPU-only numerical-gate, color, and damaged-progress checks for rev2."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("roi_red_veto_rev2_test_module", Path(__file__).with_name("run.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def logits_and_score(value=1.0):
    logits = [-4.0] * 21
    logits[3] = value
    return logits, r.stable_sigmoid(value)


def one_step_case(old_logit=5.46875, new_logit=5.5, index=11):
    logits = [-6.0] * 21
    logits[index] = new_logit
    return logits, index, r.stable_sigmoid(new_logit), r.stable_sigmoid(old_logit)


def make_row(name="x.jpg", score=0.75, index=3, label=0, roi=0):
    logits = [-4.0] * 21
    logits[index] = math.log(score / (1 - score))
    replay = r.stable_sigmoid(logits[index])
    gate = r.gate_result(logits, index, replay, replay)
    return {"file_name": name, "image_sha256": "a" * 64, "width": 40, "height": 20,
            "old_score": replay, "replay_score": replay, "abs_difference": 0.0,
            "view_logits": logits, "max_index": index, "view_box": list(r.views(40, 20)[index]),
            "roi_red_pixels": roi, "candidate_label": label,
            "gate_branch": gate["branch"], "gate": gate}


def test_bf16_helpers_and_order():
    assert r.bf16_value(r.bf16_bits(5.5)) == 5.5
    assert r.bf16_value(r.bf16_bits(5.46875)) == 5.46875
    assert r.bf16_value(r.bf16_bits(1.00390625)) == 1.0
    assert r.bf16_value(r.bf16_bits(1.01171875)) == 1.015625
    for value in (-1.0, -0.0, 0.0, 1.0, 5.46875, 5.5):
        bits = r.bf16_bits(value)
        assert r.bits_from_key(r.bf16_key(bits)) == bits
    keys = [r.bf16_key(r.bf16_bits(value)) for value in (-1.0, -0.0, 0.0, 1.0)]
    assert keys == sorted(keys) and len(set(keys)) == 4
    assert r.bf16_key(r.bf16_bits(-0.0)) + 1 == r.bf16_key(r.bf16_bits(0.0))
    with pytest.raises(ValueError):
        r.bf16_bits(float("nan"))
    with pytest.raises(ValueError):
        r.bf16_bits(float("inf"))


def test_exact_gate_tie_and_threshold():
    logits, score = logits_and_score()
    gate = r.gate_result(logits, 3, score, score)
    assert gate["branch"] == "exact" and gate["bf16_key_distance"] == 0
    logits[5] = logits[3]
    with pytest.raises(ValueError, match="argmax"):
        r.gate_result(logits, 5, score, score)
    with pytest.raises(ValueError, match="sigmoid"):
        r.gate_result(logits, 3, score + 1e-12, score)
    z = math.log(0.55 / 0.45)
    logits, score = logits_and_score(z)
    assert int(score >= 0.55) == 1
    with pytest.raises(ValueError, match="label"):
        r.gate_result(logits, 3, score, 0.55 - 1e-8)
    r.gate_result(logits, 3, score, score + 9.9e-7)
    with pytest.raises(ValueError):
        r.gate_result(logits, 3, score, score + 1.01e-6)
    with pytest.raises(ValueError):
        r.gate_result(logits[:-1], 3, score, score)
    logits[8] = float("nan")
    with pytest.raises(ValueError):
        r.gate_result(logits, 3, score, score)


def test_one_bf16_step_passes_real_case():
    logits, index, new_score, old_score = one_step_case()
    gate = r.gate_result(logits, index, new_score, old_score)
    assert gate["branch"] == "bf16_one_step"
    assert gate["bf16_key_distance"] == 1
    assert gate["old_logit_bf16"] == 5.46875
    assert gate["new_logit_bf16"] == 5.5
    assert gate["old_logit_reconstructed"] != gate["old_logit_bf16"]
    assert gate["old_probability_reconstruction_error"] <= 1e-12
    assert abs(gate["abs_difference"] - 0.0001286575555758951) < 1e-15
    assert gate["auxiliary_cap"] == 0.002


def test_two_bf16_steps_rejected():
    logits, index, new_score, old_score = one_step_case(old_logit=5.4375)
    with pytest.raises(ValueError, match="distance"):
        r.gate_result(logits, index, new_score, old_score)


def test_auxiliary_cap_rejected():
    old_score = r.stable_sigmoid(5.46875)
    new_logit = 5.5
    assert r.exception_gate(old_score, new_logit, old_score + 0.0019)["branch"] == "bf16_one_step"
    with pytest.raises(ValueError, match="auxiliary cap"):
        r.exception_gate(old_score, new_logit, old_score + 0.0021)


def test_label_flip_rejected_within_one_step():
    threshold_logit = math.log(0.55 / 0.45)
    key = r.bf16_key(r.bf16_bits(threshold_logit))
    lower_key = key if r.bf16_value(r.bf16_bits(threshold_logit)) <= threshold_logit else key - 1
    old_logit = r.bf16_value(r.bits_from_key(lower_key))
    new_logit = r.bf16_value(r.bits_from_key(lower_key + 1))
    old_score, new_score = r.stable_sigmoid(old_logit), r.stable_sigmoid(new_logit)
    assert int(old_score >= 0.55) == 0 and int(new_score >= 0.55) == 1
    with pytest.raises(ValueError, match="label"):
        r.exception_gate(old_score, new_logit, new_score)


def test_bad_reconstruction_zero_one_and_grid_rejected():
    with pytest.raises(ValueError, match="BF16-grid"):
        r.exception_gate(0.7 + 1e-10, 0.84765625, 0.71)
    for value in (0.0, 1.0):
        with pytest.raises(ValueError, match="0 or 1"):
            r.exception_gate(value, 5.5, 0.9)
    old_score = r.stable_sigmoid(5.46875)
    with pytest.raises(ValueError, match="BF16-representable"):
        r.exception_gate(old_score, 5.5001, r.stable_sigmoid(5.5001))


def test_local_color_and_views():
    array = np.zeros((20, 40, 3), dtype=np.uint8)
    array[3, 30] = [255, 0, 0]
    image = Image.fromarray(array)
    assert r.red_count(image) == 1
    assert r.red_count(image, (0, 0, 20, 20)) == 0
    assert r.red_count(image, (20, 0, 40, 20)) == 1
    with pytest.raises(ValueError):
        r.red_count(image, (0, 0, 41, 20))
    grey = Image.new("RGB", (37, 101), (20, 70, 100))
    assert r.red_count(grey) == 0
    assert all(r.red_count(grey, box) == 0 for box in r.views(*grey.size))
    assert len(r.views(*grey.size)) == 21
    assert r.views(*grey.size)[0] == (0, 0, 37, 101)


def test_strict_json_and_integer_labels():
    for value in (True, 0.0, 1.0, "1"):
        with pytest.raises(ValueError):
            r.validate_labels({"x.jpg": value}, ["x.jpg"])
    for raw in ('{"x":0,"x":1}', '{"x":NaN}'):
        with pytest.raises(ValueError):
            r.parse_json(raw)


def test_progress_recovery_and_rejects_damage(tmp_path):
    row = make_row()
    binding = {"p": "frozen"}
    item = {"binding_sha256": r.digest(binding), "row_sha256": r.digest(row), "row": row}
    path = tmp_path / "progress.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    args = (path, binding, ["x.jpg"], {"x.jpg": {"sha256": "a" * 64}},
            {"x.jpg": {"old_visual_score": str(row["old_score"])}})
    assert r.validate_progress(*args)["x.jpg"] == row
    path.write_text(json.dumps(item) + "\n{", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt progress"):
        r.validate_progress(*args)
    path.write_text(json.dumps(item) + "\n" + json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt progress"):
        r.validate_progress(*args)
    for field, value, message in (
                ("candidate_label", 1 - row["candidate_label"], "Progress label"),
                ("old_score", row["old_score"] + 1e-9, "Progress reference score"),
            ("gate_branch", "bf16_one_step", "Progress numeric gate"),
            ("gate", dict(row["gate"], bf16_key_distance=1), "Progress numeric gate")):
        damaged = dict(row)
        damaged[field] = value
        damaged_item = {"binding_sha256": r.digest(binding),
                        "row_sha256": r.digest(damaged), "row": damaged}
        path.write_text(json.dumps(damaged_item) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            r.validate_progress(*args)
    other_binding = {"p": "changed"}
    with pytest.raises(ValueError, match="binding/row hash"):
        r.validate_progress(path, other_binding, ["x.jpg"],
                            {"x.jpg": {"sha256": "a" * 64}},
                            {"x.jpg": {"old_visual_score": str(row["old_score"])}})


def test_protocol_numeric_gate_invalidation(tmp_path):
    source = Path(__file__).resolve().parents[2] / "configs/roi_red_pixel_veto_rev2_20261017/protocol_20261017.json"
    document = json.loads(source.read_text(encoding="utf-8"))
    document["numeric_gate"]["max_bf16_steps"] = 2
    bad = tmp_path / "protocol_bad.json"
    bad.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="Numeric gate"):
        r.base_inputs(bad)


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
    selected = [(f"{i}.jpg", "a" * 64) for i in range(12)]
    rows = []
    for name, digest in selected:
        row = make_row(name=name)
        row["image_sha256"] = digest
        rows.append(row)
    binding = {"p": 1}
    receipt = {"pass": True, "binding": binding, "binding_sha256": r.digest(binding),
               "count": 12, "records": rows}
    reference = {name: {"old_visual_score": str(row["old_score"])}
                 for (name, _), row in zip(selected, rows)}
    monkeypatch.setattr(r, "read", lambda **_: {"shards": [{"members": selected}]})
    monkeypatch.setattr(r, "table", lambda _: reference)
    p = {"smoke_plan": {}, "smoke_scores": {}}
    r.validate_smoke(p, receipt, binding)
    receipt["records"][1]["file_name"] = "wrong.jpg"
    with pytest.raises(ValueError, match="members mismatch"):
        r.validate_smoke(p, receipt, binding)
    receipt["records"][1]["file_name"] = "1.jpg"
    receipt["records"][1]["view_logits"][3] += 1
    with pytest.raises(ValueError, match="sigmoid|gate"):
        r.validate_smoke(p, receipt, binding)
