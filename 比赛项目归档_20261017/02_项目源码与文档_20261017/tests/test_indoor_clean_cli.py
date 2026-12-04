"""Unit tests for scripts.build_indoor_clean CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from PIL import Image


def _make_jpg(path: Path, color=(255, 0, 0), pattern: str | None = None) -> None:
    """Same pixel-pattern variation as the pipeline fixture so distinct
    image content → distinct dHashes; see test_indoor_clean_pipeline.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (128, 96), color)
    if pattern is not None:
        seed = sum(ord(c) for c in pattern)
        for y in range(96):
            for x in range(128):
                if (x + y + seed) % 3 == 0:
                    img.putpixel(
                        (x, y),
                        ((seed + x) % 256, (seed * 7 + y) % 256, (seed * 13 + x * y) % 256),
                    )
    img.save(path, format="JPEG")


def _make_label(path: Path, body: str) -> None:
    """Write label file at ``<split>/labels/<stem>.txt`` (YOLO export layout)."""
    labels_dir = path.parent.parent / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / (path.stem + ".txt")).write_text(body, encoding="utf-8")


def _build_pool(root: Path) -> None:
    a = root / "train" / "images" / "fire_a_jpeg.rf.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.jpg"
    _make_jpg(a, color=(255, 0, 0), pattern="alpha")
    _make_label(a.with_suffix(".txt"), "1 0.5 0.5 0.2 0.3\n")
    b = root / "train" / "images" / "fire_b_jpeg.rf.bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.jpg"
    _make_jpg(b, color=(0, 255, 0), pattern="charlie")  # different pattern
    _make_label(b.with_suffix(".txt"), "0 0.1 0.1 0.05 0.05\n")


def _cli_env(cwd: Path) -> dict[str, str]:
    """Build a subprocess env that imports ``scripts.*`` from *cwd*."""
    import os
    env = os.environ.copy()
    # Insert cwd at the front of PYTHONPATH so the CLI subprocess can
    # ``import scripts.indoor_clean.pipeline`` reliably across pytest
    # virtualenv configurations.
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(cwd) + (os.pathsep + existing if existing else "")
    return env


def test_cli_dry_run_prints_summary_json(tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    _build_pool(pool)
    train_out = tmp_path / "train"
    holdout_out = tmp_path / "holdout"
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "scripts/build_indoor_clean.py",
            "--source-pool", str(pool),
            "--train-out", str(train_out),
            "--holdout-out", str(holdout_out),
            "--salt", "indoor_clean_cli_test_2026",
            "--dry-run",
            "--json",
        ],
        capture_output=True, text=True,
        cwd=str(project_root),
        env=_cli_env(project_root),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema"] == "indoor_clean.v1"
    assert payload["counts"]["train"] + payload["counts"]["holdout"] == 2
    assert not train_out.exists()
    assert not holdout_out.exists()


def test_cli_missing_pool_returns_nonzero(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "scripts/build_indoor_clean.py",
            "--source-pool", str(tmp_path / "no_such_pool"),
            "--train-out", str(tmp_path / "t"),
            "--holdout-out", str(tmp_path / "h"),
            "--salt", "x",
            "--dry-run",
        ],
        capture_output=True, text=True,
        cwd=str(project_root),
        env=_cli_env(project_root),
    )
    assert result.returncode != 0


def test_cli_existing_output_is_idempotent(tmp_path: Path) -> None:
    """Re-running the CLI against an existing output directory is
    idempotent; we no longer refuse to overwrite (the previous
    fail-closed semantics blocked recovery from interrupted writes).
    """
    pool = tmp_path / "pool"
    _build_pool(pool)
    train_out = tmp_path / "train"
    holdout_out = tmp_path / "holdout"
    train_out.mkdir()
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "scripts/build_indoor_clean.py",
            "--source-pool", str(pool),
            "--train-out", str(train_out),
            "--holdout-out", str(holdout_out),
            "--salt", "indoor_clean_cli_test_2026",
        ],
        capture_output=True, text=True,
        cwd=str(project_root),
        env=_cli_env(project_root),
    )
    assert result.returncode == 0
    assert (train_out / "manifest.csv").exists()