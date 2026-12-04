"""Regression for the FP32 boundary in real-image reload acceptance."""
import numpy as np
import pytest
from scripts.metric_advancement_20261002.acceptance import _reload_head_score


@pytest.mark.parametrize("branch,n", [("S8", 8), ("S16", 16)])
def test_reload_retains_saved_cosine_quantization_near_label_boundary(branch, n):
    features = np.full((5, 1), np.float32(1 / 3), dtype=np.float32)
    text = np.full((8, 1), np.float32(0.7), dtype=np.float32)
    saved_cosine = np.float32(np.float64(features[0, 0]) * np.float64(text[0, 0]))
    coef = np.zeros(n); coef[0] = 100000.0
    head = {"scaler": {"mean": np.zeros(n).tolist(), "scale": np.ones(n).tolist()},
            "coef": [coef.tolist()], "intercept": [-float(saved_cosine) * coef[0]]}
    reloaded = _reload_head_score(features, text, head, branch)
    # The saved FP32 feature cancels its fitted intercept exactly.
    assert reloaded == 0.5
    raw = np.float64(features[0, 0]) * np.float64(text[0, 0])
    unquantized = float(1 / (1 + np.exp(-(raw * coef[0] + head["intercept"][0]))))
    assert unquantized != reloaded
    threshold = (unquantized + reloaded) / 2
    assert (reloaded >= threshold) != (unquantized >= threshold)
