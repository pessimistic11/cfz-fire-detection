from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

MODEL_ID = "facebook/dinov2-base"
REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
SEEDS = (20260721, 20260722, 20260723)
N3_RUNS = Path("F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820")
N4_REVIEW = Path("F:/AI/fire_project/c_drive_archive_20260830/data/review/N4错误图谱_20260820/错误图谱_语义终审_20260827.csv")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def new_stage(path):
    """Do not overwrite even an incomplete attempt."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def complete_stage(path, inputs):
    path = Path(path)
    files = {p.relative_to(path).as_posix(): sha256(p) for p in sorted(path.rglob("*")) if p.is_file() and p.name != "complete.json"}
    write_json(path / "complete.json", {"schema_version": 1, "inputs": inputs, "files": files})


def verified_stage(path, inputs=None):
    path = Path(path)
    record = read_json(path / "complete.json")
    if inputs is not None and record["inputs"] != inputs:
        raise ValueError("completed stage input hashes changed")
    actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p.name != "complete.json"}
    if actual != set(record["files"]):
        raise ValueError("completed stage file members changed")
    for name, digest in record["files"].items():
        if sha256(path / name) != digest:
            raise ValueError("damaged stage file: " + name)
    return record


def protocol_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_rows(rows, expected=1100):
    if len(rows) != expected or len({r["file_name"] for r in rows}) != len(rows):
        raise ValueError("image members are missing or duplicated")
    families = {}
    for row in rows:
        if int(row["label"]) not in (0, 1):
            raise ValueError("invalid binary label")
        family, fold = row["source_family"], int(row["fold"])
        if family in families and families[family] != fold:
            raise ValueError("source family crosses folds")
        families[family] = fold
    if len(families) != 5 or set(families.values()) != set(range(5)):
        raise ValueError("exactly five whole-source folds required")


def default_protocol():
    return {
        "schema_version": 1, "experiment": "dino_image_classifier_20261001", "model_id": MODEL_ID,
        "revision": REVISION, "feature": "last_layer_cls_token", "feature_dim": 768,
        "preprocessing": {"size": 518, "pad_rgb": [124, 116, 104], "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize": "bicubic_keep_aspect_center_pad", "exif_transpose": True},
        "encoder": {"fp32": True, "tf32": False, "training": False, "initial_batch": 8, "oom_batches": [4, 2, 1]},
        "head": {"C": 1.0, "solver": "lbfgs", "max_iter": 5000, "tol": 1e-6, "class_weight": None, "penalty": "l2"},
        "recall_floor": 0.94, "gate_f1": 0.894130, "gate_fp_exclusive": 158, "gate_nonworse_families": 3,
        "threshold_ties": ["f1", "recall", "widest_plateau", "lower_threshold"],
        "budget_seconds": 14400, "recovery_reserve_seconds": 2400,
        "label_disputes": ["raw_fire_relabel_dp_20662.jpg", "raw_fire_relabel_dp_20550.jpg"],
        "extra_training_data": False, "validation_claim": "source-isolated internal validation, previously studied data",
    }
