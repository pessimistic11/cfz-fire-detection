"""Indoor Fire Smoke clean builder — read-only, deterministic, fail-closed.

Transforms the raw Indoor Fire Smoke Roboflow YOLO export at
``F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke/`` into a
reproducible training candidate + domain holdout split.

This package is pure-stdlib + PyYAML + Pillow (only for dHash64 perceptual
hashing). It never loads torch / ultralytics / transformers, never writes
to forbidden pools (blind_val_v1, blind_val_v2, blind_val_v2_lockbox,
stress_blind_v1, lockbox, openfire), and refuses to overwrite an existing
output directory.

Module layout:

* :mod:`scripts.indoor_clean.safety` — forbidden-segment guard + root allow-list
* :mod:`scripts.indoor_clean.sha` — streaming SHA-256 + canonical JSON
* :mod:`scripts.indoor_clean.source_id` — Roboflow ``.rf.<32hex>.`` parser
* :mod:`scripts.indoor_clean.dhash` — dHash64 + Hamming distance
* :mod:`scripts.indoor_clean.labels` — YOLO bbox parse / image-level map
* :mod:`scripts.indoor_clean.family` — within-cluster canonical selection
* :mod:`scripts.indoor_clean.split` — deterministic 80/20 family-group split
* :mod:`scripts.indoor_clean.manifest` — manifest.csv / split_summary.json
* :mod:`scripts.indoor_clean.pipeline` — 7-step orchestrator (dry-run + apply)
* :mod:`scripts.indoor_clean.report` — human-readable + JSON report writers

See :file:`docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`
for the full contract.
"""

PACKAGE_VERSION = "1.0.0"

__all__ = ["PACKAGE_VERSION"]