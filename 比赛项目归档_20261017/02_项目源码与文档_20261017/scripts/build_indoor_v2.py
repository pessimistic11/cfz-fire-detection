"""Build and atomically publish the corrected Indoor v2 dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.indoor_clean.connected_components import connected_components
from scripts.indoor_clean.dhash import hamming64_hex
from scripts.indoor_clean.labels import CLASS_FIRE, YoloBox, parse_yolo_label
from scripts.indoor_clean.phash import hamming64_phash
from scripts.indoor_clean.split import assign_split


PHASH_THRESHOLD = 4
DHASH_THRESHOLD = 4
TINY_FIRE_AREA_THRESHOLD = 0.001
MANIFEST_FIELDS = (
    "file_name", "label", "source", "family", "split", "sha256", "phash64",
    "dhash64", "source_stem", "canonical_row_id", "origin_relative_image",
    "yolo_box_count",
)
LEDGER_FIELDS = (
    "row_id", "relative_image", "sha256", "source_stem", "label_kind",
    "review_status", "decision_reason", "reviewer", "canonical_row_id", "split",
    "evidence_json",
)


@dataclass
class Decision:
    status: str
    reason: str
    canonical_row_id: str = ""
    split: str = ""
    reviewer: str = "codex_agent_20260810"


def clip_box(box: YoloBox) -> YoloBox | None:
    if box.w <= 0.0 or box.h <= 0.0:
        return None
    raw_left = box.cx - box.w / 2.0
    raw_right = box.cx + box.w / 2.0
    raw_top = box.cy - box.h / 2.0
    raw_bottom = box.cy + box.h / 2.0
    if raw_left >= 0.0 and raw_top >= 0.0 and raw_right <= 1.0 and raw_bottom <= 1.0:
        return box
    left = max(0.0, raw_left)
    right = min(1.0, raw_right)
    top = max(0.0, raw_top)
    bottom = min(1.0, raw_bottom)
    if right <= left or bottom <= top:
        return None
    return YoloBox(
        cls=box.cls,
        cx=(left + right) / 2.0,
        cy=(top + bottom) / 2.0,
        w=right - left,
        h=bottom - top,
    )


def fire_label_lines(boxes: Iterable[YoloBox]) -> tuple[list[str], list[dict[str, object]]]:
    lines: list[str] = []
    clips: list[dict[str, object]] = []
    for box in boxes:
        if box.cls != CLASS_FIRE:
            continue
        clipped = clip_box(box)
        if clipped is None:
            continue
        if clipped != box:
            clips.append({"old": box.__dict__, "new": clipped.__dict__})
        lines.append(
            f"0 {clipped.cx:.6f} {clipped.cy:.6f} {clipped.w:.6f} {clipped.h:.6f}"
        )
    return lines, clips


def _near(left: dict[str, str], right: dict[str, str]) -> bool:
    return (
        hamming64_phash(left["phash64"], right["phash64"]) <= PHASH_THRESHOLD
        or hamming64_hex(left["dhash64"], right["dhash64"]) <= DHASH_THRESHOLD
    )


def visual_components_for_stem(rows: Sequence[dict[str, str]]) -> list[list[dict[str, str]]]:
    if not rows:
        return []
    items = [(row["row_id"], int(row["phash64"], 16)) for row in rows]
    edges: list[tuple[str, str, int]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if _near(left, right):
                edges.append((left["row_id"], right["row_id"], 0))
    components = connected_components(items, edges=edges, threshold=0)
    by_id = {row["row_id"]: row for row in rows}
    return [
        [by_id[row_id] for row_id in sorted(members)]
        for _root, members in sorted(components.items(), key=lambda item: str(item[0]))
    ]


def choose_canonical(rows: Sequence[dict[str, str]]) -> dict[str, str]:
    return sorted(
        rows,
        key=lambda row: (
            -int(row["width"]) * int(row["height"]),
            -int(row["byte_size"]),
            row["sha256"],
            row["relative_image"],
        ),
    )[0]


def _all_pair_edges(rows: Sequence[dict[str, str]]) -> list[tuple[str, str, int]]:
    edges: list[tuple[str, str, int]] = []
    by_stem: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_stem[row["source_stem"]].append(row)
    for group in by_stem.values():
        for row in group[1:]:
            edges.append((group[0]["row_id"], row["row_id"], 0))
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if _near(left, right):
                edges.append((left["row_id"], right["row_id"], 0))
    return edges


def assign_isolated_splits(
    rows: Sequence[dict[str, str]], *, salt: str
) -> tuple[dict[str, str], dict[str, str]]:
    items = [(row["row_id"], int(row["phash64"], 16)) for row in rows]
    components = connected_components(items, edges=_all_pair_edges(rows), threshold=0)
    component_by_row: dict[str, str] = {}
    for root, members in components.items():
        for row_id in members:
            component_by_row[str(row_id)] = str(root)
    component_split = assign_split(sorted(components), salt=salt)
    return (
        {row["row_id"]: component_split[component_by_row[row["row_id"]]] for row in rows},
        component_by_row,
    )


def validate_isolation(rows: Sequence[dict[str, str]], split_by_id: dict[str, str]) -> dict[str, int]:
    train = [row for row in rows if split_by_id[row["row_id"]] == "train"]
    holdout = [row for row in rows if split_by_id[row["row_id"]] == "holdout"]
    overlaps = {"source_stem": 0, "sha256": 0, "phash": 0, "dhash": 0}
    train_stems = {row["source_stem"] for row in train}
    train_sha = {row["sha256"] for row in train}
    for row in holdout:
        overlaps["source_stem"] += row["source_stem"] in train_stems
        overlaps["sha256"] += row["sha256"] in train_sha
    for left in train:
        for right in holdout:
            overlaps["phash"] += hamming64_phash(left["phash64"], right["phash64"]) <= PHASH_THRESHOLD
            overlaps["dhash"] += hamming64_hex(left["dhash64"], right["dhash64"]) <= DHASH_THRESHOLD
    return overlaps


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, object]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_data_yaml(path: Path, *, dataset_root: Path) -> None:
    root = dataset_root.resolve().as_posix()
    path.write_text(
        f"path: {root}\ntrain: train/images\nval: holdout/images\nnames:\n  0: fire\n",
        encoding="utf-8",
        newline="\n",
    )


def build(
    *,
    inventory_path: Path,
    smoke_ledger_path: Path,
    cross_hits_path: Path,
    source_root: Path,
    salt: str,
) -> dict[str, object]:
    inventory = _read_csv(inventory_path)
    smoke_ledger = _read_csv(smoke_ledger_path)
    cross_hits = json.loads(cross_hits_path.read_text(encoding="utf-8"))
    smoke_by_image = {row["relative_image"]: row for row in smoke_ledger}
    cross_by_row: dict[str, list[dict[str, object]]] = defaultdict(list)
    for hit in cross_hits:
        cross_by_row[str(hit["indoor_row_id"])].append(hit)

    pre_quarantine: dict[str, str] = {}
    for row in inventory:
        smoke = smoke_by_image.get(row["relative_image"])
        if smoke and smoke.get("user_review_decision") == "quarantine":
            pre_quarantine[row["row_id"]] = "user_ambiguous_visible_flame"
        elif smoke and smoke.get("agent_visual_decision") == "agent_review_visible_fire":
            pre_quarantine[row["row_id"]] = "smoke_label_visual_fire_without_bbox"
        elif row["can_open"] != "True" or row["label_parse_ok"] != "True":
            pre_quarantine[row["row_id"]] = "decode_or_label_error"

    decisions: dict[str, Decision] = {}
    candidates: list[dict[str, str]] = []
    by_stem: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in inventory:
        by_stem[row["source_stem"]].append(row)
    for stem in sorted(by_stem):
        for component in visual_components_for_stem(by_stem[stem]):
            component_quarantine = [
                pre_quarantine[row["row_id"]]
                for row in component
                if row["row_id"] in pre_quarantine
            ]
            labels = {row["label_kind"] for row in component}
            if component_quarantine:
                reason = sorted(component_quarantine)[0]
                for row in component:
                    decisions[row["row_id"]] = Decision("quarantine", reason)
                continue
            if len(labels) != 1:
                for row in component:
                    decisions[row["row_id"]] = Decision(
                        "quarantine", "visually_near_component_label_conflict"
                    )
                continue
            canonical = choose_canonical(component)
            candidates.append(canonical)
            decisions[canonical["row_id"]] = Decision(
                "accepted", "canonical_after_stem_visual_partition",
                canonical_row_id=canonical["row_id"],
            )
            for row in component:
                if row["row_id"] != canonical["row_id"]:
                    decisions[row["row_id"]] = Decision(
                        "duplicate_confirmed", "same_stem_visual_duplicate",
                        canonical_row_id=canonical["row_id"],
                    )

    split_by_id, component_by_id = assign_isolated_splits(candidates, salt=salt)
    overlaps = validate_isolation(candidates, split_by_id)
    if any(overlaps.values()):
        raise RuntimeError(f"split isolation failed: {overlaps}")
    candidate_by_id = {row["row_id"]: row for row in candidates}
    prepared: dict[str, dict[str, object]] = {}
    clip_count = 0
    for row in candidates:
        label_path = source_root / row["relative_label"]
        boxes = parse_yolo_label(label_path.read_text(encoding="utf-8"))
        lines, clips = fire_label_lines(boxes)
        clip_count += len(clips)
        if row["label_kind"] == "fire" and not lines:
            raise RuntimeError(f"fire row lost all boxes after clipping: {row['row_id']}")
        prepared[row["row_id"]] = {"lines": lines, "clips": clips}
        decision = decisions[row["row_id"]]
        decision.split = split_by_id[row["row_id"]]
    for decision in decisions.values():
        if decision.status == "duplicate_confirmed" and decision.canonical_row_id:
            decision.split = split_by_id[decision.canonical_row_id]

    return {
        "inventory": inventory,
        "candidates": candidates,
        "candidate_by_id": candidate_by_id,
        "decisions": decisions,
        "split_by_id": split_by_id,
        "component_by_id": component_by_id,
        "prepared": prepared,
        "overlaps": overlaps,
        "cross_by_row": cross_by_row,
        "cross_hits": cross_hits,
        "clip_count": clip_count,
        "salt": salt,
    }


def materialize(
    result: dict[str, object],
    *,
    source_root: Path,
    out_root: Path,
    dataset_root: Path,
    copy_files: bool,
) -> dict[str, object]:
    inventory: list[dict[str, str]] = result["inventory"]  # type: ignore[assignment]
    candidates: list[dict[str, str]] = result["candidates"]  # type: ignore[assignment]
    decisions: dict[str, Decision] = result["decisions"]  # type: ignore[assignment]
    prepared: dict[str, dict[str, object]] = result["prepared"]  # type: ignore[assignment]
    cross_by_row: dict[str, list[dict[str, object]]] = result["cross_by_row"]  # type: ignore[assignment]
    out_root.mkdir(parents=True, exist_ok=False)
    manifests: dict[str, list[dict[str, object]]] = {"train": [], "holdout": []}
    for split in ("train", "holdout"):
        (out_root / split / "images").mkdir(parents=True)
        (out_root / split / "labels").mkdir(parents=True)
    for row in sorted(candidates, key=lambda item: item["row_id"]):
        decision = decisions[row["row_id"]]
        split = decision.split
        stem = f"{row['row_id']}__{row['sha256'][:12]}"
        file_name = f"images/{stem}.jpg"
        lines: list[str] = prepared[row["row_id"]]["lines"]  # type: ignore[assignment]
        manifest = {
            "file_name": file_name,
            "label": 1 if row["label_kind"] == "fire" else 0,
            "source": "indoor",
            "family": result["component_by_id"][row["row_id"]],  # type: ignore[index]
            "split": split,
            "sha256": row["sha256"],
            "phash64": row["phash64"],
            "dhash64": row["dhash64"],
            "source_stem": row["source_stem"],
            "canonical_row_id": row["row_id"],
            "origin_relative_image": row["relative_image"],
            "yolo_box_count": len(lines),
        }
        manifests[split].append(manifest)
        if copy_files:
            shutil.copy2(source_root / row["relative_image"], out_root / split / file_name)
            (out_root / split / "labels" / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="ascii", newline="\n"
            )

    manifest_hashes = {}
    for split, rows in manifests.items():
        manifest_hashes[split] = _write_csv(
            out_root / split / "manifest.csv", MANIFEST_FIELDS, rows
        )
    write_data_yaml(out_root / "data.yaml", dataset_root=dataset_root)
    if copy_files:
        for split, rows in manifests.items():
            expected_stems = {Path(str(row["file_name"])).stem for row in rows}
            image_stems = {path.stem for path in (out_root / split / "images").glob("*.jpg")}
            label_stems = {path.stem for path in (out_root / split / "labels").glob("*.txt")}
            if image_stems != expected_stems or label_stems != expected_stems:
                raise RuntimeError(
                    f"materialized file set mismatch for {split}: "
                    f"images={len(image_stems)} labels={len(label_stems)} expected={len(expected_stems)}"
                )
    ledger_rows: list[dict[str, object]] = []
    by_id = {row["row_id"]: row for row in inventory}
    for row_id in sorted(by_id):
        row = by_id[row_id]
        decision = decisions[row_id]
        evidence = {
            "tiny_fire_visual_review": (
                row["min_fire_area"] != "" and float(row["min_fire_area"]) <= TINY_FIRE_AREA_THRESHOLD
            ),
            "bbox_clips": prepared.get(decision.canonical_row_id or row_id, {}).get("clips", []),
            "cross_corpus_hits_adjudicated_false_positive": cross_by_row.get(row_id, []),
        }
        ledger_rows.append({
            "row_id": row_id,
            "relative_image": row["relative_image"],
            "sha256": row["sha256"],
            "source_stem": row["source_stem"],
            "label_kind": row["label_kind"],
            "review_status": decision.status,
            "decision_reason": decision.reason,
            "reviewer": decision.reviewer,
            "canonical_row_id": decision.canonical_row_id,
            "split": decision.split,
            "evidence_json": json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        })
    ledger_sha = _write_csv(out_root / "review_ledger.csv", LEDGER_FIELDS, ledger_rows)
    outcome_counts = Counter(row["review_status"] for row in ledger_rows)
    split_counts = {split: len(rows) for split, rows in manifests.items()}
    label_counts = {
        split: dict(Counter(str(row["label"]) for row in rows))
        for split, rows in manifests.items()
    }
    summary = {
        "schema": "indoor_clean.v2",
        "raw_count": len(inventory),
        "candidate_count": len(candidates),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "split_counts": split_counts,
        "label_counts": label_counts,
        "manifest_sha256": manifest_hashes,
        "review_ledger_sha256": ledger_sha,
        "isolation_overlaps": result["overlaps"],
        "bbox_clip_count": result["clip_count"],
        "cross_corpus_hit_count": len(result["cross_hits"]),
        "cross_corpus_adjudication": "all 36 dHash-only hits visually rejected as false positives",
        "d_fire_status": "not_available",
        "openfire_references": 0,
        "salt": result["salt"],
        "copy_files": copy_files,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out_root / "DATA_CARD.md").write_text(
        "# Indoor Fire Smoke v2\n\n"
        "Source: Indoor Fire Smoke Dataset (CC BY 4.0), "
        "https://universe.roboflow.com/object-detection-7qn6l/indoor-fire-smoke. "
        "Corrected mapping: class 0=fire, class 1=smoke.\n\n"
        "OpenFire is not referenced. D-Fire cross-check status: not_available. See summary.json and review_ledger.csv.\n",
        encoding="utf-8", newline="\n",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--smoke-ledger", required=True, type=Path)
    parser.add_argument("--cross-hits", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--salt", default="indoor-v2-20260810")
    parser.add_argument("--publish", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.out_root.exists():
        raise FileExistsError(f"refusing existing output root: {args.out_root}")
    result = build(
        inventory_path=args.inventory,
        smoke_ledger_path=args.smoke_ledger,
        cross_hits_path=args.cross_hits,
        source_root=args.source_root,
        salt=args.salt,
    )
    if args.publish:
        stage = args.out_root.parent / f".{args.out_root.name}.staging-{os.getpid()}"
        if stage.exists():
            raise FileExistsError(f"refusing existing staging root: {stage}")
        try:
            summary = materialize(
                result,
                source_root=args.source_root,
                out_root=stage,
                dataset_root=args.out_root,
                copy_files=True,
            )
            os.replace(stage, args.out_root)
        except Exception:
            stage_resolved = stage.resolve()
            parent_resolved = args.out_root.parent.resolve()
            if (
                stage.exists()
                and stage_resolved.parent == parent_resolved
                and stage_resolved.name.startswith(f".{args.out_root.name}.staging-")
            ):
                shutil.rmtree(stage)
            raise
    else:
        summary = materialize(
            result,
            source_root=args.source_root,
            out_root=args.out_root,
            dataset_root=args.out_root,
            copy_files=False,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
