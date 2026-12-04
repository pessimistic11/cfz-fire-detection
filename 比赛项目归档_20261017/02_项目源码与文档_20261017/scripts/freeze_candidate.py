"""Freeze candidate snapshots from configs/candidates_val.yaml.

A frozen candidate is a snapshot of a single candidate's full configuration
(threshold, mode, model list, trigger/slice parameters) written to a
timestamped YAML under ``configs/frozen_candidates/``. Frozen snapshots are
the only inputs the blind-evaluation scripts accept (no live reading from
``candidates_val.yaml``), which makes the eval pool independent of
in-progress candidate edits.

Discipline:
1. Filename scheme: ``YYYYMMDD_HHMMSS_<name>.yaml``.
2. Same name within one second would collide; if a path with the same
   suffix already exists we append ``_v2``, ``_v3`` ...
3. Loaded frozen yamls expose *both* the original candidate fields and
   freeze-time metadata (``frozen_at``, ``intended_use``, ``eval_pool``).
"""
from __future__ import annotations
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _sanitize_name(candidate_name: str) -> str:
    """Sanitize a candidate name for safe use in a YAML filename."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate_name)


def freeze_from_yaml(candidates_yaml: Path, candidate_name: str,
                     intended_use: str, eval_pool: str,
                     output_dir: Path) -> Path:
    """Copy a candidate from ``candidates_yaml`` to a frozen snapshot.

    Parameters
    ----------
    candidates_yaml:
        Path to a YAML file containing a top-level ``candidates:`` list.
    candidate_name:
        The ``name`` field of the candidate to freeze.
    intended_use:
        Short description of why this snapshot is being frozen. Recorded
        verbatim into the frozen yaml as ``intended_use``.
    eval_pool:
        Which eval pool this snapshot targets (``blind_val_v1_dev`` /
        ``blind_val_v1_lockbox`` / ``stress_blind_v1``). Recorded into the
        frozen yaml as ``eval_pool``.
    output_dir:
        Directory to write the new snapshot into. Created if missing.
    """
    cfg = _read_yaml(candidates_yaml)
    candidates = cfg.get("candidates") or []
    target = None
    for c in candidates:
        if c.get("name") == candidate_name:
            target = c
            break
    if target is None:
        raise SystemExit(f"candidate {candidate_name!r} not in {candidates_yaml}")

    # Strip keys that don't belong in the frozen snapshot (factory config).
    ignore = {"images_dir", "output_dir", "device", "expected_count", "outputs"}
    snapshot = {k: v for k, v in target.items() if k not in ignore}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = _sanitize_name(candidate_name)
    base = output_dir / f"{ts}_{safe}.yaml"
    if base.exists():
        for i in range(2, 100):
            cand = output_dir / f"{ts}_{safe}_v{i}.yaml"
            if not cand.exists():
                base = cand
                break
    snapshot["frozen_at"] = datetime.now().isoformat(timespec="seconds")
    snapshot["intended_use"] = intended_use
    snapshot["eval_pool"] = eval_pool
    _write_yaml(base, snapshot)
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", required=True, type=Path,
                   help="YAML containing top-level 'candidates:' list")
    p.add_argument("--candidate", required=True,
                   help="Candidate name to freeze")
    p.add_argument("--intended-use", required=True)
    p.add_argument("--eval-pool", required=True)
    p.add_argument("--output-dir", default=Path("configs/frozen_candidates"),
                   type=Path)
    args = p.parse_args()

    out = freeze_from_yaml(
        candidates_yaml=args.candidates,
        candidate_name=args.candidate,
        intended_use=args.intended_use,
        eval_pool=args.eval_pool,
        output_dir=args.output_dir,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()