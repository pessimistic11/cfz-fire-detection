"""CPU-only checks for the diagnostic gate, color rule, and strict JSON."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "roi_red_veto_diagnostic_test_module", Path(__file__).with_name("run_diagnostic.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def logits_and_score(value=1.0, index=3):
    logits = [-4.0] * 21
    logits[index] = value
    return logits, index, r.stable_sigmoid(value)


def bf16_sigmoid_case(old_logit, new_logit, index=11):
    logits = [-6.0] * 21
    logits[index] = new_logit
    return logits, index, r.stable_sigmoid(new_logit), r.stable_sigmoid(old_logit)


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
    with pytest.raises(ValueError):
        r.bf16_bits(float("nan"))
    with pytest.raises(ValueError):
        r.bf16_bits(float("inf"))


def test_exact_gate_and_hard_errors():
    logits, index, score = logits_and_score()
    gate = r.diagnostic_gate(logits, index, score, score)
    assert gate["branch"] == "exact" and gate["reason"] is None
    assert gate["bf16_key_distance"] == 0 and not gate["label_changed"]
    bad = list(logits)
    bad[5] = bad[index]
    with pytest.raises(ValueError, match="argmax"):
        r.diagnostic_gate(bad, 5, score, score)
    with pytest.raises(ValueError, match="sigmoid"):
        r.diagnostic_gate(logits, index, score + 1e-12, score)
    with pytest.raises(ValueError, match="21-view"):
        r.diagnostic_gate(logits[:-1], index, score, score)
    nan = list(logits)
    nan[8] = float("nan")
    with pytest.raises(ValueError, match="21-view"):
        r.diagnostic_gate(nan, index, score, score)


def test_one_step_is_collected_not_raised():
    logits, index, new_score, old_score = bf16_sigmoid_case(5.46875, 5.5)
    gate = r.diagnostic_gate(logits, index, new_score, old_score)
    assert gate["branch"] == "bf16_one_step" and gate["reason"] is None
    assert gate["bf16_key_distance"] == 1
    assert gate["old_logit_bf16"] == 5.46875 and gate["new_logit_bf16"] == 5.5
    assert abs(gate["abs_difference"] - 0.0001286575555758951) < 1e-15
    assert gate["one_step_numeric_pass"] is True


def test_two_step_is_gross():
    logits, index, new_score, old_score = bf16_sigmoid_case(5.4375, 5.5)
    gate = r.diagnostic_gate(logits, index, new_score, old_score)
    assert gate["branch"] == "gross_score_mismatch"
    assert "bf16_distance_2" in gate["reason"]
    assert gate["bf16_key_distance"] == 2


def test_label_change_is_gross():
    threshold_logit = math.log(0.55 / 0.45)
    key = r.bf16_key(r.bf16_bits(threshold_logit))
    lower_key = key if r.bf16_value(r.bf16_bits(threshold_logit)) <= threshold_logit else key - 1
    old_logit = r.bf16_value(r.bits_from_key(lower_key))
    new_logit = r.bf16_value(r.bits_from_key(lower_key + 1))
    logits = [-6.0] * 21
    logits[4] = new_logit
    old_score, new_score = r.stable_sigmoid(old_logit), r.stable_sigmoid(new_logit)
    assert int(old_score >= 0.55) == 0 and int(new_score >= 0.55) == 1
    gate = r.diagnostic_gate(logits, 4, new_score, old_score)
    assert gate["branch"] == "gross_score_mismatch"
    assert "label_changed" in gate["reason"]
    assert gate["one_step_numeric_pass"] is True


def test_zero_one_and_bad_reconstruction_are_gross():
    logits, index, score = logits_and_score(0.84765625)
    gate = r.diagnostic_gate(logits, index, score, 0.0)
    assert gate["branch"] == "gross_score_mismatch"
    assert "old_probability_0_or_1" in gate["reason"]
    gate = r.diagnostic_gate(logits, index, score, 1.0)
    assert "old_probability_0_or_1" in gate["reason"]
    gate = r.diagnostic_gate(logits, index, score, 0.7 + 1e-10)
    assert gate["branch"] == "gross_score_mismatch"
    assert "bad_reconstruction" in gate["reason"]


def test_non_bf16_new_logit_is_gross():
    logits = [-6.0] * 21
    logits[2] = 5.5001
    new_score = r.stable_sigmoid(5.5001)
    old_score = r.stable_sigmoid(5.46875)
    gate = r.diagnostic_gate(logits, 2, new_score, old_score)
    assert gate["branch"] == "gross_score_mismatch"
    assert "new_logit_not_bf16" in gate["reason"]


def test_local_color_and_views():
    assert len(r.views(101, 37)) == 21
    assert r.views(1, 1) == [(0, 0, 1, 1)] * 21
    assert r.views(100, 200)[-1] == (70, 140, 100, 200)
    assert r.views(200, 100)[-1] == (140, 70, 200, 100)
    assert r.red_count(Image.new("RGB", (3, 4), (255, 0, 0))) == 12
    assert r.red_count(Image.new("RGB", (3, 4), (255, 255, 255))) == 0
    assert r.red_count(Image.new("RGB", (4, 4), (255, 0, 0)), (1, 1, 3, 3)) == 4


def test_strict_json_rejects_duplicates_and_nonfinite():
    for raw in ['{"a":0,"a":1}', '{"a":NaN}', '{"a":Infinity}']:
        with pytest.raises(ValueError):
            r.parse_json(raw)


def test_gate_failure_can_continue_collection():
    """The diagnostic gate returns gross rows; it does not stop the collection loop."""
    rows = []
    for old_logit, new_logit in [(5.46875, 5.5), (5.4375, 5.5), (5.46875, 5.5)]:
        logits, index, new_score, old_score = bf16_sigmoid_case(old_logit, new_logit)
        rows.append(r.diagnostic_gate(logits, index, new_score, old_score)["branch"])
    assert rows == ["bf16_one_step", "gross_score_mismatch", "bf16_one_step"]
