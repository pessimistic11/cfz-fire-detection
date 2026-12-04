"""Prepare the Indoor v2 human-review package.

This command is deliberately pre-publication only: it scans raw Indoor
Fire Smoke files, computes stable identity/hash fields, emits review
queues and contact sheets, and never writes train/holdout manifests.
Human terminal decisions are still required before A-R3 can publish v2.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.indoor_clean.connected_components import connected_components
from scripts.indoor_clean.dhash import dhash64, hamming64_hex
from scripts.indoor_clean.labels import CLASS_FIRE, YoloBox, parse_yolo_label
from scripts.indoor_clean.phash import hamming64_phash, phash64
from scripts.indoor_clean.sha import stream_sha256

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "valid", "test")
PHASH_THRESHOLD = 4
DHASH_THRESHOLD = 4
TINY_FIRE_AREA_THRESHOLD = 0.001
EXPECTED_FIRE_COUNT = 2624
EXPECTED_SMOKE_ONLY_COUNT = 2376

QUEUE_FIELDS = (
    "queue_id",
    "source_stem",
    "sha256",
    "relative_image",
    "label_kind",
    "issue_categories",
    "suggested_action",
    "review_status",
    "reviewer",
    "recorded_at_utc",
    "rationale",
    "old_value_json",
    "new_value_json",
    "context_json",
)


@dataclass(frozen=True)
class InventoryRow:
    row_id: str
    source_stem: str
    roboflow_hash: str
    origin_split: str
    relative_image: str
    relative_label: str
    sha256: str
    dhash64: str
    phash64: str
    width: int
    height: int
    byte_size: int
    can_open: bool
    label_parse_ok: bool
    label_error: str
    box_count: int
    fire_box_count: int
    smoke_box_count: int
    label_kind: str
    min_fire_area: float | None
    bbox_out_of_bounds: bool


@dataclass(frozen=True)
class ReviewQueueRow:
    queue_id: str
    source_stem: str
    sha256: str
    relative_image: str
    label_kind: str
    issue_categories: tuple[str, ...]
    suggested_action: str
    old_value: object = None
    new_value: object = None
    context: dict[str, object] = field(default_factory=dict)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_source_stem(stem: str) -> tuple[str, str]:
    marker = ".rf."
    lower = stem.lower()
    marker_at = lower.rfind(marker)
    if marker_at < 0:
        raise ValueError(f"stem missing Roboflow marker .rf.<32hex>: {stem!r}")
    source = stem[:marker_at]
    rf_hash = stem[marker_at + len(marker):]
    if len(rf_hash) != 32:
        raise ValueError(f"stem has non-32 Roboflow hash: {stem!r}")
    int(rf_hash, 16)
    source = source.casefold()
    for suffix in ("_jpg", "_jpeg", "_png", "_bmp", "_webp", "_tif", "_tiff"):
        if source.endswith(suffix):
            source = source[: -len(suffix)]
            break
    source = source.replace("\\", "/").split("/")[-1]
    source = "_".join(part for part in source.replace("-", "_").split("_") if part)
    if not source:
        raise ValueError(f"empty canonical source stem for {stem!r}")
    return source, rf_hash.lower()


def _iter_image_label_pairs(source_pool: Path) -> Iterable[tuple[str, Path, Path]]:
    for split in SPLITS:
        images_dir = source_pool / split / "images"
        labels_dir = source_pool / split / "labels"
        if not images_dir.is_dir():
            continue
        for image_path in sorted(images_dir.iterdir(), key=lambda p: p.name.casefold()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            yield split, image_path, label_path


def _safe_rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _image_size(path: Path) -> tuple[int, int, bool]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return int(img.width), int(img.height), True
    except (UnidentifiedImageError, OSError, ValueError):
        return 0, 0, False


def _parse_boxes(label_path: Path) -> tuple[list[YoloBox], bool, str]:
    if not label_path.is_file():
        return [], False, f"missing label file: {label_path}"
    try:
        return parse_yolo_label(label_path.read_text(encoding="utf-8")), True, ""
    except Exception as exc:
        return [], False, str(exc)


def _bbox_out_of_bounds(box: YoloBox) -> bool:
    left = box.cx - box.w / 2.0
    right = box.cx + box.w / 2.0
    top = box.cy - box.h / 2.0
    bottom = box.cy + box.h / 2.0
    return left < 0.0 or top < 0.0 or right > 1.0 or bottom > 1.0


def scan_inventory(source_pool: Path) -> list[InventoryRow]:
    rows: list[InventoryRow] = []
    for split, image_path, label_path in _iter_image_label_pairs(source_pool):
        source_stem, rf_hash = _canonical_source_stem(image_path.stem)
        width, height, can_open = _image_size(image_path)
        boxes, label_ok, label_error = _parse_boxes(label_path)
        fire_boxes = [b for b in boxes if b.cls == CLASS_FIRE]
        smoke_boxes = [b for b in boxes if b.cls != CLASS_FIRE]
        min_fire_area = min((b.w * b.h for b in fire_boxes), default=None)
        if not label_ok:
            label_kind = "label_error"
        elif fire_boxes:
            label_kind = "fire"
        elif boxes:
            label_kind = "smoke_only"
        else:
            label_kind = "empty_label"
        row_id = hashlib.sha256(str(image_path).casefold().encode("utf-8")).hexdigest()[:16]
        try:
            d_hash = dhash64(str(image_path)) if can_open else ""
            p_hash = phash64(image_path) if can_open else ""
        except Exception:
            d_hash = ""
            p_hash = ""
            can_open = False
        rows.append(InventoryRow(
            row_id=row_id,
            source_stem=source_stem,
            roboflow_hash=rf_hash,
            origin_split=split,
            relative_image=_safe_rel(image_path, source_pool),
            relative_label=_safe_rel(label_path, source_pool) if label_path.exists() else "",
            sha256=stream_sha256(image_path),
            dhash64=d_hash,
            phash64=p_hash,
            width=width,
            height=height,
            byte_size=image_path.stat().st_size,
            can_open=can_open,
            label_parse_ok=label_ok,
            label_error=label_error,
            box_count=len(boxes),
            fire_box_count=len(fire_boxes),
            smoke_box_count=len(smoke_boxes),
            label_kind=label_kind,
            min_fire_area=min_fire_area,
            bbox_out_of_bounds=any(_bbox_out_of_bounds(b) for b in boxes),
        ))
    return rows


def _pairs_within(rows: Sequence[InventoryRow], attr: str, threshold: int) -> list[tuple[str, str, int]]:
    available = [row for row in rows if getattr(row, attr)]
    edges: list[tuple[str, str, int]] = []
    for i, left in enumerate(available):
        for right in available[i + 1:]:
            if attr == "dhash64":
                distance = hamming64_hex(left.dhash64, right.dhash64)
            else:
                distance = hamming64_phash(left.phash64, right.phash64)
            if distance <= threshold:
                edges.append((left.row_id, right.row_id, distance))
    return edges


def _same_stem_edges(rows: Sequence[InventoryRow]) -> list[tuple[str, str, int]]:
    by_stem: dict[str, list[InventoryRow]] = defaultdict(list)
    for row in rows:
        by_stem[row.source_stem].append(row)
    edges: list[tuple[str, str, int]] = []
    for group in by_stem.values():
        if len(group) < 2:
            continue
        first = group[0]
        for row in group[1:]:
            edges.append((first.row_id, row.row_id, 0))
    return edges


def _component_context(rows: Sequence[InventoryRow]) -> dict[str, dict[str, object]]:
    item_hashes = [(row.row_id, int(row.phash64 or "0", 16)) for row in rows]
    edge_sets = {
        "same_stem_conflict": _same_stem_edges(rows),
        "dhash_conflict": _pairs_within(rows, "dhash64", DHASH_THRESHOLD),
        "phash_conflict": _pairs_within(rows, "phash64", PHASH_THRESHOLD),
    }
    all_edges = [edge for edges in edge_sets.values() for edge in edges]
    components = connected_components(item_hashes, edges=all_edges, threshold=PHASH_THRESHOLD)
    component_by_row: dict[str, str] = {}
    for root, members in components.items():
        if len(members) <= 1:
            continue
        for member in members:
            component_by_row[str(member)] = str(root)
    reasons_by_row: dict[str, set[str]] = defaultdict(set)
    distances_by_row: dict[str, list[dict[str, object]]] = defaultdict(list)
    for reason, edges in edge_sets.items():
        for left, right, distance in edges:
            reasons_by_row[left].add(reason)
            reasons_by_row[right].add(reason)
            distances_by_row[left].append({"peer": right, "reason": reason, "distance": distance})
            distances_by_row[right].append({"peer": left, "reason": reason, "distance": distance})
    return {
        row.row_id: {
            "component_id": component_by_row.get(row.row_id, ""),
            "component_issue_categories": sorted(reasons_by_row.get(row.row_id, set())),
            "near_duplicate_edges": sorted(distances_by_row.get(row.row_id, []), key=lambda x: (str(x["reason"]), str(x["peer"]))),
        }
        for row in rows
    }


def _scan_cross_pool(cross_pool: Path, rows: Sequence[InventoryRow]) -> list[dict[str, object]]:
    indoor_by_sha = defaultdict(list)
    for row in rows:
        indoor_by_sha[row.sha256].append(row)
    cross_hashes: list[tuple[Path, str, str, str]] = []
    for path in sorted(cross_pool.rglob("*"), key=lambda p: str(p).casefold()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        try:
            sha = stream_sha256(path)
            dh = dhash64(str(path))
            ph = phash64(path)
        except Exception:
            continue
        cross_hashes.append((path, sha, dh, ph))
    hits: list[dict[str, object]] = []
    for path, sha, dh, ph in cross_hashes:
        for row in indoor_by_sha.get(sha, []):
            hits.append({
                "match_type": "exact_sha",
                "indoor_row_id": row.row_id,
                "indoor_relative_image": row.relative_image,
                "cross_path": str(path),
                "distance": 0,
            })
        for row in rows:
            if row.phash64 and hamming64_phash(row.phash64, ph) <= PHASH_THRESHOLD:
                hits.append({
                    "match_type": "cross_corpus_phash",
                    "indoor_row_id": row.row_id,
                    "indoor_relative_image": row.relative_image,
                    "cross_path": str(path),
                    "distance": hamming64_phash(row.phash64, ph),
                })
            if row.dhash64 and hamming64_hex(row.dhash64, dh) <= DHASH_THRESHOLD:
                hits.append({
                    "match_type": "cross_corpus_dhash",
                    "indoor_row_id": row.row_id,
                    "indoor_relative_image": row.relative_image,
                    "cross_path": str(path),
                    "distance": hamming64_hex(row.dhash64, dh),
                })
    return hits


def build_review_queue(
    rows: Sequence[InventoryRow],
    *,
    cross_hits: Sequence[dict[str, object]] = (),
) -> list[ReviewQueueRow]:
    contexts = _component_context(rows)
    issues_by_row: dict[str, set[str]] = defaultdict(set)
    context_by_row: dict[str, dict[str, object]] = defaultdict(dict)
    for row in rows:
        if row.label_kind == "smoke_only":
            issues_by_row[row.row_id].add("smoke_only_no_fire_review")
        if row.label_kind in {"empty_label", "label_error"} or not row.can_open:
            issues_by_row[row.row_id].add("manifest_audit_pending")
        if row.bbox_out_of_bounds:
            issues_by_row[row.row_id].add("out_of_bounds_bbox_review")
        if row.min_fire_area is not None and row.min_fire_area <= TINY_FIRE_AREA_THRESHOLD:
            issues_by_row[row.row_id].add("tiny_fire_bbox_review")
        component_issues = contexts[row.row_id]["component_issue_categories"]
        for issue in component_issues:
            issues_by_row[row.row_id].add(str(issue))
        if component_issues:
            context_by_row[row.row_id].update(contexts[row.row_id])
    for hit in cross_hits:
        row_id = str(hit["indoor_row_id"])
        issues_by_row[row_id].add("cross_corpus_near_duplicate")
        context_by_row[row_id].setdefault("cross_corpus_hits", []).append(hit)

    queue: list[ReviewQueueRow] = []
    row_by_id = {row.row_id: row for row in rows}
    for row_id in sorted(issues_by_row, key=lambda x: row_by_id[x].relative_image):
        row = row_by_id[row_id]
        issues = tuple(sorted(issues_by_row[row_id]))
        suggested = "human_decide"
        if "cross_corpus_near_duplicate" in issues:
            suggested = "quarantine_or_reject_if_same_source"
        elif "out_of_bounds_bbox_review" in issues:
            suggested = "clip_relabel_or_quarantine"
        elif "smoke_only_no_fire_review" in issues:
            suggested = "accept_no_visible_fire_or_quarantine"
        elif "tiny_fire_bbox_review" in issues:
            suggested = "accept_if_visible_fire_else_quarantine"
        queue.append(ReviewQueueRow(
            queue_id=f"rq_{len(queue) + 1:06d}",
            source_stem=row.source_stem,
            sha256=row.sha256,
            relative_image=row.relative_image,
            label_kind=row.label_kind,
            issue_categories=issues,
            suggested_action=suggested,
            old_value={"label_kind": row.label_kind, "bbox_out_of_bounds": row.bbox_out_of_bounds, "min_fire_area": row.min_fire_area},
            new_value=None,
            context=context_by_row.get(row_id, {}),
        ))
    return queue


def _write_inventory(path: Path, rows: Sequence[InventoryRow]) -> None:
    fieldnames = list(asdict(rows[0]).keys()) if rows else [f.name for f in InventoryRow.__dataclass_fields__.values()]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _write_queue(path: Path, queue: Sequence[ReviewQueueRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        for row in queue:
            writer.writerow({
                "queue_id": row.queue_id,
                "source_stem": row.source_stem,
                "sha256": row.sha256,
                "relative_image": row.relative_image,
                "label_kind": row.label_kind,
                "issue_categories": ";".join(row.issue_categories),
                "suggested_action": row.suggested_action,
                "review_status": "",
                "reviewer": "",
                "recorded_at_utc": "",
                "rationale": "",
                "old_value_json": json.dumps(row.old_value, ensure_ascii=False, sort_keys=True),
                "new_value_json": "",
                "context_json": json.dumps(row.context, ensure_ascii=False, sort_keys=True),
            })


def _write_contact_sheets(
    out_dir: Path,
    source_pool: Path,
    queue: Sequence[ReviewQueueRow],
    *,
    batch_size: int,
    thumb_size: int,
) -> list[str]:
    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    paths: list[str] = []
    cols = 5
    label_h = 58
    cell_w = thumb_size
    cell_h = thumb_size + label_h
    for batch_idx in range(0, len(queue), batch_size):
        batch = queue[batch_idx: batch_idx + batch_size]
        rows_count = (len(batch) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, rows_count * cell_h), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(batch):
            x = (i % cols) * cell_w
            y = (i // cols) * cell_h
            img_path = source_pool / row.relative_image
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                    img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                    ox = x + (thumb_size - img.width) // 2
                    sheet.paste(img, (ox, y))
            except Exception:
                draw.rectangle([x, y, x + thumb_size - 1, y + thumb_size - 1], outline="red")
                draw.text((x + 4, y + 4), "decode failed", fill="red", font=font)
            label = f"{row.queue_id}\n{row.label_kind}\n{_short_issue_codes(row.issue_categories)}"
            draw.text((x + 4, y + thumb_size + 4), label, fill="black", font=font)
        filename = f"review_batch_{batch_idx // batch_size + 1:04d}.jpg"
        path = sheets_dir / filename
        sheet.save(path, format="JPEG", quality=92)
        paths.append(path.relative_to(out_dir).as_posix())
    return paths


def _short_issue_codes(issues: Sequence[str]) -> str:
    code_by_issue = {
        "smoke_only_no_fire_review": "SMOKE",
        "same_stem_conflict": "STEM",
        "phash_conflict": "PHASH",
        "dhash_conflict": "DHASH",
        "out_of_bounds_bbox_review": "OOB",
        "tiny_fire_bbox_review": "TINY",
        "cross_corpus_near_duplicate": "CROSS",
        "manifest_audit_pending": "MANIFEST",
    }
    return " ".join(code_by_issue.get(issue, issue[:8].upper()) for issue in issues)


def _write_index_html(out_dir: Path, queue: Sequence[ReviewQueueRow], sheets: Sequence[str]) -> None:
    rows = "\n".join(
        f"<tr><td>{html.escape(row.queue_id)}</td><td>{html.escape(row.label_kind)}</td>"
        f"<td>{html.escape(';'.join(row.issue_categories))}</td>"
        f"<td>{html.escape(row.relative_image)}</td></tr>"
        for row in queue[:500]
    )
    links = "\n".join(f'<li><a href="{html.escape(path)}">{html.escape(path)}</a></li>' for path in sheets)
    body = f"""<!doctype html>
<meta charset="utf-8">
<title>Indoor v2 Review Package</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
td, th {{ border: 1px solid #ccc; padding: 4px 6px; font-size: 12px; }}
</style>
<h1>Indoor v2 Review Package</h1>
<p>Contact sheets are visual aids only. Terminal decisions must be written in review_queue.csv.</p>
<ul>{links}</ul>
<table><thead><tr><th>queue_id</th><th>label</th><th>issues</th><th>image</th></tr></thead><tbody>{rows}</tbody></table>
"""
    (out_dir / "review_index.html").write_text(body, encoding="utf-8")


def prepare_review_package(
    *,
    source_pool: Path,
    out_dir: Path,
    cross_corpus_pool: Sequence[Path],
    batch_size: int,
    thumb_size: int,
) -> dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to write into non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = scan_inventory(source_pool)
    cross_hits: list[dict[str, object]] = []
    cross_status: list[dict[str, object]] = []
    for pool in cross_corpus_pool:
        if pool.is_dir():
            hits = _scan_cross_pool(pool, rows)
            cross_hits.extend(hits)
            cross_status.append({"path": str(pool), "status": "scanned", "hit_count": len(hits)})
        else:
            cross_status.append({"path": str(pool), "status": "not_available", "hit_count": 0})
    queue = build_review_queue(rows, cross_hits=cross_hits)
    _write_inventory(out_dir / "inventory.csv", rows)
    _write_queue(out_dir / "review_queue.csv", queue)
    (out_dir / "cross_corpus_hits.json").write_text(
        json.dumps(cross_hits, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    sheets = _write_contact_sheets(out_dir, source_pool, queue, batch_size=batch_size, thumb_size=thumb_size)
    _write_index_html(out_dir, queue, sheets)
    counts = Counter(row.label_kind for row in rows)
    issue_counts = Counter(issue for row in queue for issue in row.issue_categories)
    summary = {
        "schema": "indoor_review_prep.v1",
        "generated_at_utc": _utc_now(),
        "source_pool": str(source_pool),
        "raw_image_count": len(rows),
        "expected_raw_image_count": 5000,
        "raw_count_matches_expected": len(rows) == 5000,
        "label_kind_counts": dict(sorted(counts.items())),
        "expected_fire_count": EXPECTED_FIRE_COUNT,
        "fire_count_matches_expected": counts.get("fire", 0) == EXPECTED_FIRE_COUNT,
        "expected_smoke_only_count": EXPECTED_SMOKE_ONLY_COUNT,
        "smoke_only_count_matches_expected": (
            counts.get("smoke_only", 0) == EXPECTED_SMOKE_ONLY_COUNT
        ),
        "review_queue_count": len(queue),
        "pending_review_count": len(queue),
        "issue_counts": dict(sorted(issue_counts.items())),
        "cross_corpus_pools": cross_status,
        "openfire_references": 0,
        "contact_sheet_count": len(sheets),
        "outputs": {
            "inventory_csv": "inventory.csv",
            "review_queue_csv": "review_queue.csv",
            "cross_corpus_hits_json": "cross_corpus_hits.json",
            "review_index_html": "review_index.html",
            "contact_sheets_dir": "contact_sheets",
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the Indoor v2 human-review package.")
    parser.add_argument("--source-pool", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cross-corpus-pool", action="append", default=[], type=Path)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--thumb-size", type=int, default=180)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = prepare_review_package(
        source_pool=args.source_pool,
        out_dir=args.out_dir,
        cross_corpus_pool=tuple(args.cross_corpus_pool),
        batch_size=args.batch_size,
        thumb_size=args.thumb_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
