"""Real-image CPU wiring check, explicitly excluded from formal model results."""
from __future__ import annotations

import argparse
import importlib.metadata
import platform
from pathlib import Path

from .common import complete_stage, default_protocol, new_stage, read_csv, sha256, verified_stage, write_json
from .evaluation import record_scores
from .features import encode, load_encoder


def smoke(project, model_dir, output):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    stage = new_stage(output)
    verified_stage(model_dir)
    rows = read_csv(Path(project)/"data/n3_20260820/official1100_grouped_folds.csv")
    selected = [next(r for r in rows if int(r["label"]) == label) for label in [0, 1]]
    paths = [Path(project)/"train/images"/r["file_name"] for r in selected]
    config = default_protocol()
    model = load_encoder(model_dir, "cpu")
    batched, performance = encode(paths, model, "cpu", config["preprocessing"], 2)
    del model
    model = load_encoder(model_dir, "cpu")
    single, _ = encode(paths, model, "cpu", config["preprocessing"], 1)
    # Synthetic head tests the inference wiring only; it is never a trained candidate.
    head = {"classes": [0, 1], "mean": [0.0]*768, "scale": [1.0]*768, "coef": [.01]+[0.0]*767, "intercept": 0.0}
    a, b = record_scores(batched, head), record_scores(single, head)
    diff = float(np.max(np.abs(batched-single)))
    checks = {"passed": bool(diff <= 1e-3 and np.array_equal(a >= .5, b >= .5)), "images": [p.name for p in paths],
              "shape": list(batched.shape), "feature_max_abs_difference": diff, "score_max_abs_difference": float(np.max(np.abs(a-b))),
              "labels_identical": bool(np.array_equal(a >= .5, b >= .5)), "encoder_reloaded": True, "device": "cpu", "performance": performance,
              "python": platform.python_version(), "packages": {p: importlib.metadata.version(p) for p in ["torch", "transformers", "Pillow", "numpy", "scikit-learn"]},
              "claim": "Engineering check in existing local environment with synthetic head; not pinned cloud evaluation, not model F1."}
    write_json(stage/"smoke.json", checks)
    if not checks["passed"]:
        raise ValueError("CPU engineering wiring check failed")
    complete_stage(stage, {"encoder": sha256(Path(model_dir)/"model.safetensors"), "images": {p.name: sha256(p) for p in paths}})
    return checks


if __name__ == "__main__":
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd()); p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); print(json.dumps(smoke(a.project, a.model_dir, a.output), indent=2))
