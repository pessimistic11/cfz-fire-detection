"""Run auditable model-assisted triage for Indoor smoke-only images.

The output is an Agent prescreen, not a human decision. It never edits the
raw dataset or the existing review ledger. Clear negatives can be promoted
only by the review policy recorded in the project plan.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


OUTPUT_FIELDS = (
    "queue_id",
    "relative_image",
    "source_stem",
    "sha256",
    "issue_categories",
    "model_scores_json",
    "max_score",
    "positive_model_count",
    "prescreen_status",
    "user_review_required",
    "prescreen_reviewer",
    "prescreen_rationale",
)


@dataclass(frozen=True)
class SmokeOnlyRow:
    queue_id: str
    relative_image: str
    source_stem: str
    sha256: str
    issue_categories: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_smoke_only_rows(queue_csv: Path) -> list[SmokeOnlyRow]:
    rows: list[SmokeOnlyRow] = []
    with queue_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("label_kind") != "smoke_only":
                continue
            rows.append(
                SmokeOnlyRow(
                    queue_id=row["queue_id"],
                    relative_image=row["relative_image"],
                    source_stem=row["source_stem"],
                    sha256=row["sha256"],
                    issue_categories=tuple(
                        sorted(filter(None, row.get("issue_categories", "").split(";")))
                    ),
                )
            )
    return rows


def classify_scores(
    scores: Sequence[float],
    *,
    low_threshold: float,
    medium_threshold: float,
    high_threshold: float,
) -> tuple[str, bool, str]:
    if not scores:
        return "agent_prescreen_error", True, "no model scores"
    high_count = sum(score >= high_threshold for score in scores)
    medium_count = sum(score >= medium_threshold for score in scores)
    maximum = max(scores)
    if high_count >= 1 or medium_count >= 2:
        return (
            "agent_prescreen_suspected_visible_fire",
            True,
            f"max={maximum:.6f}; medium_votes={medium_count}; high_votes={high_count}",
        )
    if all(score < low_threshold for score in scores):
        return (
            "agent_prescreen_no_visible_fire_high_confidence",
            False,
            f"all {len(scores)} model scores below {low_threshold:.6f}",
        )
    return (
        "agent_prescreen_model_disagreement",
        True,
        f"max={maximum:.6f}; medium_votes={medium_count}; high_votes={high_count}",
    )


def _predict_scores(
    model_path: Path,
    image_paths: Sequence[Path],
    *,
    device: str,
    imgsz: int,
    batch: int,
    prediction_conf: float,
) -> list[float]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    scores: list[float] = []
    # Ultralytics may materialize a Python path list as one in-memory batch.
    # Chunk explicitly so the CLI batch limit is also a hard memory bound.
    for start in range(0, len(image_paths), batch):
        chunk = image_paths[start : start + batch]
        results = model.predict(
            source=[str(path) for path in chunk],
            device=device,
            imgsz=imgsz,
            batch=len(chunk),
            conf=prediction_conf,
            stream=False,
            verbose=False,
            save=False,
        )
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                scores.append(0.0)
            else:
                scores.append(float(result.boxes.conf.max().item()))
    if len(scores) != len(image_paths):
        raise RuntimeError(
            f"prediction count mismatch for {model_path}: {len(scores)} != {len(image_paths)}"
        )
    return scores


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_triage(
    *,
    source_pool: Path,
    queue_csv: Path,
    model_paths: Sequence[Path],
    out_dir: Path,
    device: str,
    imgsz: int,
    batch: int,
    prediction_conf: float,
    low_threshold: float,
    medium_threshold: float,
    high_threshold: float,
    reviewer: str,
) -> dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_smoke_only_rows(queue_csv)
    if not rows:
        raise ValueError("no smoke-only rows found")
    image_paths = [source_pool / row.relative_image for row in rows]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} source images; first={missing[0]}")
    for path in model_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing model: {path}")

    model_scores: dict[str, list[float]] = {}
    for model_path in model_paths:
        model_scores[model_path.parent.parent.name] = _predict_scores(
            model_path,
            image_paths,
            device=device,
            imgsz=imgsz,
            batch=batch,
            prediction_conf=prediction_conf,
        )

    output_rows: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()
    for index, row in enumerate(rows):
        score_map = {name: values[index] for name, values in model_scores.items()}
        status, user_required, rationale = classify_scores(
            list(score_map.values()),
            low_threshold=low_threshold,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
        )
        status_counts[status] += 1
        output_rows.append(
            {
                "queue_id": row.queue_id,
                "relative_image": row.relative_image,
                "source_stem": row.source_stem,
                "sha256": row.sha256,
                "issue_categories": ";".join(row.issue_categories),
                "model_scores_json": json.dumps(score_map, sort_keys=True),
                "max_score": f"{max(score_map.values()):.8f}",
                "positive_model_count": sum(
                    value >= medium_threshold for value in score_map.values()
                ),
                "prescreen_status": status,
                "user_review_required": "1" if user_required else "0",
                "prescreen_reviewer": reviewer,
                "prescreen_rationale": rationale,
            }
        )

    output_csv = out_dir / "agent_prescreen.csv"
    _write_csv(output_csv, output_rows)
    summary = {
        "schema": "indoor_agent_prescreen.v1",
        "source_pool": str(source_pool),
        "source_queue": str(queue_csv),
        "source_queue_sha256": _sha256(queue_csv),
        "model_paths": [str(path) for path in model_paths],
        "model_sha256": {str(path): _sha256(path) for path in model_paths},
        "image_count": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "thresholds": {
            "prediction_conf": prediction_conf,
            "low": low_threshold,
            "medium": medium_threshold,
            "high": high_threshold,
        },
        "reviewer": reviewer,
        "output_csv": output_csv.name,
        "output_csv_sha256": _sha256(output_csv),
        "terminal_human_decisions_written": 0,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pool", required=True, type=Path)
    parser.add_argument("--queue-csv", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--batch", default=32, type=int)
    parser.add_argument("--prediction-conf", default=0.001, type=float)
    parser.add_argument("--low-threshold", default=0.01, type=float)
    parser.add_argument("--medium-threshold", default=0.05, type=float)
    parser.add_argument("--high-threshold", default=0.15, type=float)
    parser.add_argument("--reviewer", default="codex_agent")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = run_triage(
        source_pool=args.source_pool,
        queue_csv=args.queue_csv,
        model_paths=tuple(args.model),
        out_dir=args.out_dir,
        device=args.device,
        imgsz=args.imgsz,
        batch=args.batch,
        prediction_conf=args.prediction_conf,
        low_threshold=args.low_threshold,
        medium_threshold=args.medium_threshold,
        high_threshold=args.high_threshold,
        reviewer=args.reviewer,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
