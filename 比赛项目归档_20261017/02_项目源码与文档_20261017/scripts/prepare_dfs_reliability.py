"""Audit and freeze the DFS hard-negative reliability dataset.

The raw DFS tree is strictly read-only.  This builder parses Pascal VOC XML,
computes exact SHA-256 and the project's canonical 64-bit DCT pHash, forms
single-linkage near-duplicate components, quarantines unsafe records, assigns
component-isolated 70/30 negative splits, optionally scores candidates with the
frozen N3 seed23 model, and writes review/contact-sheet manifests.

The generated train/stress manifests are deliberately review-gated: every row
contains ``training_allowed=0`` until a semantic reviewer explicitly changes
``review_status`` to ``approved_no_visible_fire`` in a later release step.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.n3_prepare_grouped_oof import phash64, sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DFS_ROOT = Path(r"F:\AI\火灾\数据集\DFS\fireDetectVOCfinal")
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"
DEFAULT_OFFICIAL_MANIFEST = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"
DEFAULT_OFFICIAL_IMAGES = PROJECT_ROOT / "train" / "images"
DEFAULT_SCORE_MODEL = (
    PROJECT_ROOT
    / "runs" / "n3_20260820" / "recovered" / "extracted" / "n3_runs_20260820"
    / "final" / "yolo11n_official1100_seed20260723" / "weights" / "last.pt"
)

SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
ALLOWED_CLASSES = frozenset({"fire", "smoke", "other"})
PHASH_THRESHOLD = 4
BOUNDARY_PHASH_MIN = 5
BOUNDARY_PHASH_MAX = 8
TINY_BOX_AREA_RATIO = 0.01
SPLIT_SEED = 20260829
HOLDOUT_FRACTION = 0.30
SEED23_SCREENING_THRESHOLD = 0.0061644616


ALL_AUDIT_FIELDS = (
    "file_name", "image_path", "xml_path", "bytes", "sha256", "phash64",
    "xml_bytes", "xml_sha256",
    "decode_ok", "actual_width", "actual_height", "xml_parse_ok", "xml_filename",
    "xml_filename_match", "xml_width", "xml_height", "xml_size_match", "classes",
    "class_set", "image_label", "negative_subtype", "object_count", "fire_boxes",
    "smoke_boxes", "other_boxes", "invalid_class_count", "invalid_bbox_count",
    "out_of_bounds_bbox_count", "tiny_bbox_count", "min_bbox_area_ratio",
    "mean_brightness", "mean_saturation", "fire_color_fraction", "exact_group_id",
    "exact_group_size", "exact_representative", "is_exact_representative",
    "exact_class_set_conflict", "exact_binary_label_conflict", "component_id",
    "component_size", "component_label_set", "official_near_overlap_count",
    "nearest_official_distance", "quarantine_reasons", "audit_ok",
)

NEGATIVE_REVIEW_FIELDS = (
    "review_id", "file_name", "image_path", "sha256", "phash64", "classes",
    "negative_subtype", "component_id", "component_size", "provisional_split",
    "n3_seed23_score", "n3_seed23_predicted_fire", "mean_brightness",
    "mean_saturation", "fire_color_fraction", "priority_reasons", "quarantine_reasons",
    "review_status", "review_decision", "reviewer", "review_notes", "training_allowed",
)

POOL_FIELDS = (
    "file_name", "image_path", "label", "negative_subtype", "sha256", "phash64",
    "component_id", "component_size", "provisional_split", "review_status",
    "training_allowed", "n3_seed23_score", "source_dataset",
)


def _norm_name(value: str) -> str:
    return value.strip().replace("\\", "/").casefold()


def _fmt_float(value: float | None, digits: int = 8) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)


def _write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sha256_file(path)


def _finite(value: str | None) -> float:
    if value is None:
        raise ValueError("missing numeric value")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite numeric value: {value!r}")
    return number


def negative_subtype(classes: Iterable[str]) -> str:
    class_set = set(classes)
    if "fire" in class_set:
        return ""
    has_smoke = "smoke" in class_set
    has_other = "other" in class_set
    if has_smoke and has_other:
        return "smoke+other"
    if has_smoke:
        return "smoke-only"
    if has_other:
        return "other-only"
    return "empty-or-background"


def parse_voc(xml_path: Path, image_name: str, actual_width: int, actual_height: int) -> dict[str, object]:
    result: dict[str, object] = {
        "xml_parse_ok": False,
        "xml_filename": "",
        "xml_filename_match": False,
        "xml_width": 0,
        "xml_height": 0,
        "xml_size_match": False,
        "classes": [],
        "object_count": 0,
        "fire_boxes": 0,
        "smoke_boxes": 0,
        "other_boxes": 0,
        "invalid_class_count": 0,
        "invalid_bbox_count": 0,
        "out_of_bounds_bbox_count": 0,
        "tiny_bbox_count": 0,
        "min_bbox_area_ratio": None,
        "xml_error": "",
    }
    try:
        root = ET.parse(xml_path).getroot()
        xml_filename = (root.findtext("filename") or "").strip()
        width = int(round(_finite(root.findtext("size/width"))))
        height = int(round(_finite(root.findtext("size/height"))))
        result.update(
            xml_parse_ok=True,
            xml_filename=xml_filename,
            xml_filename_match=_norm_name(xml_filename) == _norm_name(image_name),
            xml_width=width,
            xml_height=height,
            xml_size_match=width == actual_width and height == actual_height,
        )
        classes: list[str] = []
        min_area: float | None = None
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip().casefold()
            classes.append(name)
            result["object_count"] = int(result["object_count"]) + 1
            if name in ALLOWED_CLASSES:
                result[f"{name}_boxes"] = int(result[f"{name}_boxes"]) + 1
            else:
                result["invalid_class_count"] = int(result["invalid_class_count"]) + 1
            box = obj.find("bndbox")
            try:
                if box is None:
                    raise ValueError("missing bndbox")
                xmin = _finite(box.findtext("xmin"))
                ymin = _finite(box.findtext("ymin"))
                xmax = _finite(box.findtext("xmax"))
                ymax = _finite(box.findtext("ymax"))
                if xmax <= xmin or ymax <= ymin:
                    raise ValueError("non-positive bbox")
                area_ratio = ((xmax - xmin) * (ymax - ymin)) / max(1.0, actual_width * actual_height)
                min_area = area_ratio if min_area is None else min(min_area, area_ratio)
                if area_ratio < TINY_BOX_AREA_RATIO:
                    result["tiny_bbox_count"] = int(result["tiny_bbox_count"]) + 1
                if xmin < 0 or ymin < 0 or xmax > actual_width or ymax > actual_height:
                    result["out_of_bounds_bbox_count"] = int(result["out_of_bounds_bbox_count"]) + 1
            except (TypeError, ValueError):
                result["invalid_bbox_count"] = int(result["invalid_bbox_count"]) + 1
        result["classes"] = classes
        result["min_bbox_area_ratio"] = min_area
    except (ET.ParseError, OSError, TypeError, ValueError) as exc:
        result["xml_error"] = str(exc)
    return result


def image_statistics(image: Image.Image) -> tuple[float, float, float]:
    rgb = image.convert("RGB")
    rgb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    maximum = arr.max(axis=2)
    minimum = arr.min(axis=2)
    saturation = np.where(maximum > 0, (maximum - minimum) / np.maximum(maximum, 1e-6), 0)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    fire_like = (r >= 0.55) & (r >= g * 1.05) & (g >= b * 1.15) & (saturation >= 0.25)
    brightness = float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    return brightness, float(saturation.mean()), float(fire_like.mean())


class UnionFind:
    def __init__(self, ids: Iterable[int]) -> None:
        self.parent = {item: item for item in ids}
        self.rank = {item: 0 for item in ids}

    def find(self, item: int) -> int:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b] or (self.rank[a] == self.rank[b] and a > b):
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


@dataclass
class _BKNode:
    value: int
    payloads: list[int]
    children: dict[int, "_BKNode"]


class BKTree:
    """Small deterministic BK-tree for 64-bit Hamming distance."""

    def __init__(self) -> None:
        self.root: _BKNode | None = None

    def add(self, value: int, payload: int) -> None:
        if self.root is None:
            self.root = _BKNode(value, [payload], {})
            return
        node = self.root
        while True:
            distance = (value ^ node.value).bit_count()
            if distance == 0:
                node.payloads.append(payload)
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BKNode(value, [payload], {})
                return
            node = child

    def query(self, value: int, radius: int) -> list[tuple[int, int]]:
        if self.root is None:
            return []
        out: list[tuple[int, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (value ^ node.value).bit_count()
            if distance <= radius:
                out.extend((payload, distance) for payload in node.payloads)
            low, high = distance - radius, distance + radius
            for edge, child in node.children.items():
                if low <= edge <= high:
                    stack.append(child)
        return sorted(out, key=lambda item: (item[1], item[0]))


def near_components(phashes: Sequence[str], threshold: int = PHASH_THRESHOLD) -> tuple[list[int], list[tuple[int, int, int]]]:
    tree = BKTree()
    union = UnionFind(range(len(phashes)))
    edges: list[tuple[int, int, int]] = []
    for index, value_hex in enumerate(phashes):
        value = int(value_hex, 16)
        matches = tree.query(value, threshold)
        for previous, distance in matches:
            union.union(index, previous)
            edges.append((previous, index, distance))
        tree.add(value, index)
    roots = [union.find(index) for index in range(len(phashes))]
    return roots, edges


def deterministic_component_splits(
    component_rows: dict[str, list[dict[str, object]]],
    *,
    seed: int = SPLIT_SEED,
    holdout_fraction: float = HOLDOUT_FRACTION,
) -> dict[str, str]:
    """Assign exactly rounded 70/30 component splits within subtype signatures."""
    strata: dict[str, list[str]] = defaultdict(list)
    for component_id, rows in component_rows.items():
        signature = "+".join(sorted({str(row["negative_subtype"]) for row in rows}))
        strata[signature].append(component_id)
    split: dict[str, str] = {}
    for signature, component_ids in sorted(strata.items()):
        ordered = sorted(
            component_ids,
            key=lambda component_id: hashlib.sha256(
                f"{seed}|{signature}|{component_id}".encode("utf-8")
            ).hexdigest(),
        )
        target = int(round(len(ordered) * holdout_fraction))
        if len(ordered) >= 2:
            target = min(len(ordered) - 1, max(1, target))
        elif ordered:
            target = 0
        holdout = set(ordered[:target])
        for component_id in ordered:
            split[component_id] = "stress" if component_id in holdout else "train"
    return split


def _score_images(image_paths: Sequence[Path], model_path: Path, device: str, imgsz: int, batch: int) -> dict[str, float]:
    if not image_paths:
        return {}
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    scores: dict[str, float] = {}
    # Passing a long Python list to some Ultralytics versions can accumulate the
    # whole result set (and, on an 8 GB laptop GPU, retain enough tensors to
    # exhaust VRAM).  Explicit chunks keep the high-water mark bounded and also
    # make progress/recovery visible.
    for start in range(0, len(image_paths), batch):
        chunk = image_paths[start : start + batch]
        results = model.predict(
            source=[str(path) for path in chunk],
            conf=0.001,
            imgsz=imgsz,
            device=device,
            batch=len(chunk),
            verbose=False,
            stream=False,
        )
        if len(results) != len(chunk):
            raise RuntimeError(f"N3 scoring count mismatch: {len(results)} != {len(chunk)}")
        for path, result in zip(chunk, results, strict=True):
            confidences = result.boxes.conf
            scores[path.name] = float(confidences.max().item()) if len(confidences) else 0.0
        done = min(start + len(chunk), len(image_paths))
        if done == len(image_paths) or done % 25 == 0:
            print(
                json.dumps(
                    {"stage": "n3_seed23_scoring", "done": done, "total": len(image_paths)},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    return scores


def _font(size: int = 15) -> ImageFont.ImageFont:
    candidates = (
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "simhei.ttf",
    )
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def make_contact_sheets(rows: Sequence[dict[str, object]], output_dir: Path, *, prefix: str, per_sheet: int = 20) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns, rows_per_sheet = 5, max(1, math.ceil(per_sheet / 5))
    cell_w, cell_h, caption_h = 260, 185, 68
    font = _font(14)
    created: list[Path] = []
    for sheet_index, start in enumerate(range(0, len(rows), per_sheet), start=1):
        page = rows[start : start + per_sheet]
        canvas = Image.new("RGB", (columns * cell_w, rows_per_sheet * (cell_h + caption_h)), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, row in enumerate(page):
            col, line = offset % columns, offset // columns
            x, y = col * cell_w, line * (cell_h + caption_h)
            try:
                with Image.open(str(row["image_path"])) as opened:
                    thumb = ImageOps.contain(opened.convert("RGB"), (cell_w - 8, cell_h - 8))
                px = x + (cell_w - thumb.width) // 2
                py = y + (cell_h - thumb.height) // 2
                canvas.paste(thumb, (px, py))
            except OSError:
                draw.rectangle((x + 4, y + 4, x + cell_w - 4, y + cell_h - 4), fill="#dddddd")
                draw.text((x + 8, y + 8), "DECODE ERROR", fill="#a00000", font=font)
            score = row.get("n3_seed23_score", "")
            score_text = "NA" if score in (None, "") else f"{float(score):.4f}"
            caption = (
                f"{row.get('review_id', '')}  {row.get('file_name', '')}\n"
                f"{row.get('negative_subtype', '')}  N3={score_text}\n"
                f"{row.get('component_id', '')}  {row.get('review_status', '')}"
            )
            draw.multiline_text((x + 5, y + cell_h + 3), caption, fill="#111827", font=font, spacing=2)
            draw.rectangle((x, y, x + cell_w - 1, y + cell_h + caption_h - 1), outline="#cbd5e1", width=1)
        path = output_dir / f"{prefix}_{sheet_index:03d}.jpg"
        canvas.save(path, quality=90, optimize=True)
        created.append(path)
    return created


def _quarantine_reasons(row: dict[str, object]) -> list[str]:
    reasons: list[str] = []
    if not row["decode_ok"]:
        reasons.append("image_decode_error")
    if not row["xml_parse_ok"]:
        reasons.append("xml_parse_error")
    if row["xml_parse_ok"] and not row["xml_filename_match"]:
        reasons.append("xml_filename_mismatch")
    if row["xml_parse_ok"] and not row["xml_size_match"]:
        reasons.append("xml_size_mismatch")
    if int(row["invalid_class_count"]) > 0:
        reasons.append("invalid_class")
    if int(row["invalid_bbox_count"]) > 0:
        reasons.append("invalid_bbox")
    if int(row["out_of_bounds_bbox_count"]) > 0:
        reasons.append("out_of_bounds_bbox")
    if row.get("exact_binary_label_conflict"):
        reasons.append("exact_binary_label_conflict")
    if row.get("official_near_overlap_count", 0):
        reasons.append("official_phash_near_overlap")
    return reasons


def build(args: argparse.Namespace) -> dict[str, object]:
    dfs_root = args.dfs_root.resolve()
    image_root = dfs_root / "JPEGImages"
    xml_root = dfs_root / "Annotations"
    if not image_root.is_dir() or not xml_root.is_dir():
        raise FileNotFoundError(f"invalid DFS root: {dfs_root}")
    images = sorted(
        (path for path in image_root.iterdir() if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES),
        key=lambda path: path.name.casefold(),
    )
    xml_by_stem = {path.stem.casefold(): path for path in xml_root.glob("*.xml")}
    if not images:
        raise ValueError("DFS image directory is empty")

    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(images, start=1):
        xml_path = xml_by_stem.get(image_path.stem.casefold())
        row: dict[str, object] = {
            "file_name": image_path.name,
            "image_path": str(image_path),
            "xml_path": str(xml_path) if xml_path else "",
            "bytes": image_path.stat().st_size,
            "sha256": sha256_file(image_path),
            "phash64": "",
            "xml_bytes": xml_path.stat().st_size if xml_path else 0,
            "xml_sha256": sha256_file(xml_path) if xml_path else "",
            "decode_ok": False,
            "actual_width": 0,
            "actual_height": 0,
            "mean_brightness": "",
            "mean_saturation": "",
            "fire_color_fraction": "",
        }
        try:
            with Image.open(image_path) as opened:
                opened.load()
                width, height = opened.size
                brightness, saturation, fire_fraction = image_statistics(opened)
            row.update(
                decode_ok=True,
                actual_width=width,
                actual_height=height,
                phash64=phash64(image_path),
                mean_brightness=_fmt_float(brightness),
                mean_saturation=_fmt_float(saturation),
                fire_color_fraction=_fmt_float(fire_fraction),
            )
        except (OSError, ValueError):
            width, height = 0, 0
        if xml_path is None:
            parsed = {
                "xml_parse_ok": False, "xml_filename": "", "xml_filename_match": False,
                "xml_width": 0, "xml_height": 0, "xml_size_match": False, "classes": [],
                "object_count": 0, "fire_boxes": 0, "smoke_boxes": 0, "other_boxes": 0,
                "invalid_class_count": 0, "invalid_bbox_count": 0,
                "out_of_bounds_bbox_count": 0, "tiny_bbox_count": 0,
                "min_bbox_area_ratio": None, "xml_error": "missing_xml",
            }
        else:
            parsed = parse_voc(xml_path, image_path.name, width, height)
        row.update(parsed)
        classes = [str(value) for value in row["classes"]]
        class_set = sorted(set(classes))
        row["classes"] = ";".join(classes)
        row["class_set"] = ";".join(class_set)
        row["image_label"] = 1 if "fire" in class_set else 0
        row["negative_subtype"] = negative_subtype(class_set)
        row["min_bbox_area_ratio"] = _fmt_float(row["min_bbox_area_ratio"])
        rows.append(row)
        if index % 500 == 0 or index == len(images):
            print(json.dumps({"stage": "audit", "done": index, "total": len(images)}, ensure_ascii=False), flush=True)

    # Exact SHA groups and deterministic representatives.
    sha_groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        sha_groups[str(row["sha256"])].append(index)
    duplicate_rows: list[dict[str, object]] = []
    conflict_rows: list[dict[str, object]] = []
    canonical_indices: list[int] = []
    for sha, members in sorted(sha_groups.items()):
        representative = min(members, key=lambda idx: _norm_name(str(rows[idx]["file_name"])))
        canonical_indices.append(representative)
        class_sets = sorted({str(rows[idx]["class_set"]) for idx in members})
        labels = sorted({int(rows[idx]["image_label"]) for idx in members})
        group_id = f"sha_{sha[:16]}"
        for idx in members:
            rows[idx].update(
                exact_group_id=group_id,
                exact_group_size=len(members),
                exact_representative=rows[representative]["file_name"],
                is_exact_representative=idx == representative,
                exact_class_set_conflict=len(class_sets) > 1,
                exact_binary_label_conflict=len(labels) > 1,
            )
            if len(members) > 1:
                duplicate_rows.append({
                    "exact_group_id": group_id,
                    "sha256": sha,
                    "group_size": len(members),
                    "representative": rows[representative]["file_name"],
                    "file_name": rows[idx]["file_name"],
                    "class_set": rows[idx]["class_set"],
                    "image_label": rows[idx]["image_label"],
                    "class_set_conflict": int(len(class_sets) > 1),
                    "binary_label_conflict": int(len(labels) > 1),
                })
        if len(class_sets) > 1:
            conflict_rows.append({
                "conflict_type": "exact_class_set_conflict",
                "group_id": group_id,
                "sha256": sha,
                "members": ";".join(str(rows[idx]["file_name"]) for idx in members),
                "class_sets": "|".join(class_sets),
                "labels": ";".join(map(str, labels)),
                "quarantine_required": int(len(labels) > 1),
            })

    canonical_indices.sort(key=lambda idx: _norm_name(str(rows[idx]["file_name"])))
    canonical_rows = [rows[index] for index in canonical_indices]
    roots, near_edges = near_components([str(row["phash64"]) for row in canonical_rows])
    component_members: dict[int, list[int]] = defaultdict(list)
    for local_index, root in enumerate(roots):
        component_members[root].append(local_index)
    ordered_components = sorted(
        component_members.values(),
        key=lambda members: min(_norm_name(str(canonical_rows[idx]["file_name"])) for idx in members),
    )
    component_id_by_local: dict[int, str] = {}
    component_rows_output: list[dict[str, object]] = []
    for number, members in enumerate(ordered_components, start=1):
        component_id = f"pc_{number:05d}"
        label_set = sorted({int(canonical_rows[idx]["image_label"]) for idx in members})
        for local_index in members:
            component_id_by_local[local_index] = component_id
            canonical_rows[local_index].update(
                component_id=component_id,
                component_size=len(members),
                component_label_set=";".join(map(str, label_set)),
            )
            component_rows_output.append({
                "component_id": component_id,
                "component_size": len(members),
                "file_name": canonical_rows[local_index]["file_name"],
                "sha256": canonical_rows[local_index]["sha256"],
                "phash64": canonical_rows[local_index]["phash64"],
                "image_label": canonical_rows[local_index]["image_label"],
                "negative_subtype": canonical_rows[local_index]["negative_subtype"],
                "component_label_set": ";".join(map(str, label_set)),
            })

    # Propagate canonical component metadata to exact copies.
    component_by_sha = {
        str(row["sha256"]): (row["component_id"], row["component_size"], row["component_label_set"])
        for row in canonical_rows
    }
    for row in rows:
        component_id, component_size, label_set = component_by_sha[str(row["sha256"])]
        row.update(component_id=component_id, component_size=component_size, component_label_set=label_set)

    # Compare canonical DFS rows to the frozen official manifest.
    official = _read_csv(args.official_manifest)
    official_tree = BKTree()
    for index, row in enumerate(official):
        official_tree.add(int(row["phash64"], 16), index)
    canonical_overlap_rows: list[dict[str, object]] = []
    boundary_rows: list[dict[str, object]] = []
    overlap_by_sha: dict[str, list[tuple[dict[str, str], int]]] = defaultdict(list)
    for row in canonical_rows:
        value = int(str(row["phash64"]), 16)
        for official_index, distance in official_tree.query(value, BOUNDARY_PHASH_MAX):
            official_row = official[official_index]
            payload = {
                "dfs_file_name": row["file_name"],
                "dfs_sha256": row["sha256"],
                "dfs_label": row["image_label"],
                "dfs_phash64": row["phash64"],
                "official_file_name": official_row["file_name"],
                "official_label": official_row["label"],
                "official_sha256": official_row["sha256"],
                "official_phash64": official_row["phash64"],
                "phash_distance": distance,
            }
            if distance <= PHASH_THRESHOLD:
                canonical_overlap_rows.append(payload)
                overlap_by_sha[str(row["sha256"])].append((official_row, distance))
            elif distance >= BOUNDARY_PHASH_MIN:
                boundary_rows.append(payload)
    for row in rows:
        matches = overlap_by_sha.get(str(row["sha256"]), [])
        row["official_near_overlap_count"] = len(matches)
        row["nearest_official_distance"] = min((distance for _, distance in matches), default="")
        reasons = _quarantine_reasons(row)
        row["quarantine_reasons"] = ";".join(reasons)
        row["audit_ok"] = int(not reasons)

    # Materialize the overlap ledger at raw-file granularity.  Exact duplicate
    # copies remain visible, while the canonical flag makes unique-image counts
    # unambiguous (the current corpus has one three-copy overlap group).
    overlap_rows: list[dict[str, object]] = []
    for row in rows:
        for official_row, distance in overlap_by_sha.get(str(row["sha256"]), []):
            overlap_rows.append({
                "dfs_file_name": row["file_name"],
                "dfs_sha256": row["sha256"],
                "dfs_label": row["image_label"],
                "dfs_phash64": row["phash64"],
                "is_exact_representative": int(bool(row["is_exact_representative"])),
                "official_file_name": official_row["file_name"],
                "official_label": official_row["label"],
                "official_sha256": official_row["sha256"],
                "official_phash64": official_row["phash64"],
                "phash_distance": distance,
            })

    negative_canonical = [row for row in canonical_rows if int(row["image_label"]) == 0]
    scores: dict[str, float] = {}
    if args.score_cache:
        cached_rows = _read_csv(args.score_cache)
        scores = {
            row["file_name"]: float(row["n3_seed23_score"])
            for row in cached_rows
            if row.get("n3_seed23_score", "") != ""
        }
        missing_scores = sorted(
            str(row["file_name"]) for row in negative_canonical
            if str(row["file_name"]) not in scores
        )
        if missing_scores:
            raise ValueError(f"score cache missing {len(missing_scores)} DFS negatives: {missing_scores[:5]}")
    elif args.score_model:
        model_path = args.score_model.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"score model missing: {model_path}")
        print(json.dumps({"stage": "n3_seed23_scoring", "images": len(negative_canonical)}, ensure_ascii=False), flush=True)
        scores = _score_images(
            [Path(str(row["image_path"])) for row in negative_canonical],
            model_path,
            args.device,
            args.imgsz,
            args.batch,
        )

    negative_components: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in negative_canonical:
        negative_components[str(row["component_id"])].append(row)
    split_by_component = deterministic_component_splits(negative_components)
    review_rows: list[dict[str, object]] = []
    for number, row in enumerate(
        sorted(negative_canonical, key=lambda item: _norm_name(str(item["file_name"]))), start=1
    ):
        quarantine = str(row["quarantine_reasons"])
        priority: list[str] = []
        if row["exact_class_set_conflict"]:
            priority.append("exact_class_set_conflict")
        if int(row["component_size"]) > 1:
            priority.append("near_duplicate_component")
        if "1" in str(row["component_label_set"]).split(";"):
            priority.append("mixed_label_phash_component")
        if int(row["tiny_bbox_count"]) > 0:
            priority.append("tiny_bbox")
        if float(row["fire_color_fraction"] or 0) >= 0.08:
            priority.append("high_fire_color_fraction")
        score = scores.get(str(row["file_name"]))
        if score is not None and score >= 0.25:
            priority.append("high_n3_score")
        review_status = "excluded_quarantine" if quarantine else "pending_semantic_review"
        review_rows.append({
            "review_id": f"dfs_neg_{number:04d}",
            "file_name": row["file_name"],
            "image_path": row["image_path"],
            "sha256": row["sha256"],
            "phash64": row["phash64"],
            "classes": row["classes"],
            "negative_subtype": row["negative_subtype"],
            "component_id": row["component_id"],
            "component_size": row["component_size"],
            "provisional_split": split_by_component[str(row["component_id"])],
            "n3_seed23_score": _fmt_float(score),
            "n3_seed23_predicted_fire": "" if score is None else int(score >= SEED23_SCREENING_THRESHOLD),
            "mean_brightness": row["mean_brightness"],
            "mean_saturation": row["mean_saturation"],
            "fire_color_fraction": row["fire_color_fraction"],
            "priority_reasons": ";".join(priority),
            "quarantine_reasons": quarantine,
            "review_status": review_status,
            "review_decision": "",
            "reviewer": "",
            "review_notes": "",
            "training_allowed": 0,
        })

    pool_rows: dict[str, list[dict[str, object]]] = {"train": [], "stress": []}
    review_by_name = {str(row["file_name"]): row for row in review_rows}
    for row in negative_canonical:
        review = review_by_name[str(row["file_name"])]
        split = str(review["provisional_split"])
        pool_rows[split].append({
            "file_name": row["file_name"],
            "image_path": row["image_path"],
            "label": 0,
            "negative_subtype": row["negative_subtype"],
            "sha256": row["sha256"],
            "phash64": row["phash64"],
            "component_id": row["component_id"],
            "component_size": row["component_size"],
            "provisional_split": split,
            "review_status": review["review_status"],
            "training_allowed": 0,
            "n3_seed23_score": review["n3_seed23_score"],
            "source_dataset": "DFS_fireDetectVOCfinal",
        })

    quarantine_rows = [row for row in rows if str(row["quarantine_reasons"])]
    manifest_dir = args.output / "manifests"
    hashes: dict[str, str] = {}
    raw_inventory: list[dict[str, object]] = []
    for row in rows:
        raw_inventory.append({
            "kind": "image",
            "relative_path": f"JPEGImages/{row['file_name']}",
            "bytes": row["bytes"],
            "sha256": row["sha256"],
        })
        if row["xml_path"]:
            raw_inventory.append({
                "kind": "annotation",
                "relative_path": f"Annotations/{Path(str(row['xml_path'])).name}",
                "bytes": row["xml_bytes"],
                "sha256": row["xml_sha256"],
            })
    class_names = dfs_root / "class_names.txt"
    if class_names.is_file():
        raw_inventory.append({
            "kind": "metadata",
            "relative_path": "class_names.txt",
            "bytes": class_names.stat().st_size,
            "sha256": sha256_file(class_names),
        })
    hashes["raw_file_inventory.csv"] = _write_csv(
        manifest_dir / "raw_file_inventory.csv",
        ("kind", "relative_path", "bytes", "sha256"),
        raw_inventory,
    )
    hashes["dfs_all_audit.csv"] = _write_csv(manifest_dir / "dfs_all_audit.csv", ALL_AUDIT_FIELDS, rows)
    hashes["exact_duplicate_groups.csv"] = _write_csv(
        manifest_dir / "exact_duplicate_groups.csv",
        ("exact_group_id", "sha256", "group_size", "representative", "file_name", "class_set", "image_label", "class_set_conflict", "binary_label_conflict"),
        duplicate_rows,
    )
    hashes["perceptual_components.csv"] = _write_csv(
        manifest_dir / "perceptual_components.csv",
        ("component_id", "component_size", "file_name", "sha256", "phash64", "image_label", "negative_subtype", "component_label_set"),
        sorted(component_rows_output, key=lambda item: (str(item["component_id"]), _norm_name(str(item["file_name"])))),
    )
    hashes["perceptual_near_pairs.csv"] = _write_csv(
        manifest_dir / "perceptual_near_pairs.csv",
        ("left_file_name", "right_file_name", "phash_distance"),
        [
            {
                "left_file_name": canonical_rows[left]["file_name"],
                "right_file_name": canonical_rows[right]["file_name"],
                "phash_distance": distance,
            }
            for left, right, distance in sorted(near_edges, key=lambda item: (item[2], item[0], item[1]))
        ],
    )
    hashes["official_near_overlap.csv"] = _write_csv(
        manifest_dir / "official_near_overlap.csv",
        ("dfs_file_name", "dfs_sha256", "dfs_label", "dfs_phash64", "is_exact_representative", "official_file_name", "official_label", "official_sha256", "official_phash64", "phash_distance"),
        sorted(overlap_rows, key=lambda item: (int(item["phash_distance"]), str(item["dfs_file_name"]), str(item["official_file_name"]))),
    )
    hashes["official_phash_boundary_5_8.csv"] = _write_csv(
        manifest_dir / "official_phash_boundary_5_8.csv",
        ("dfs_file_name", "dfs_sha256", "dfs_label", "dfs_phash64", "official_file_name", "official_label", "official_sha256", "official_phash64", "phash_distance"),
        sorted(boundary_rows, key=lambda item: (int(item["phash_distance"]), str(item["dfs_file_name"]), str(item["official_file_name"]))),
    )
    hashes["annotation_conflicts.csv"] = _write_csv(
        manifest_dir / "annotation_conflicts.csv",
        ("conflict_type", "group_id", "sha256", "members", "class_sets", "labels", "quarantine_required"),
        conflict_rows,
    )
    hashes["quarantine.csv"] = _write_csv(manifest_dir / "quarantine.csv", ALL_AUDIT_FIELDS, quarantine_rows)
    hashes["negative_review.csv"] = _write_csv(manifest_dir / "negative_review.csv", NEGATIVE_REVIEW_FIELDS, review_rows)
    hashes["dfs_negative_train_pool.csv"] = _write_csv(manifest_dir / "dfs_negative_train_pool.csv", POOL_FIELDS, pool_rows["train"])
    hashes["dfs_negative_stress_holdout.csv"] = _write_csv(manifest_dir / "dfs_negative_stress_holdout.csv", POOL_FIELDS, pool_rows["stress"])

    review_sorted = sorted(
        review_rows,
        key=lambda row: (
            row["review_status"] != "pending_semantic_review",
            -float(row["n3_seed23_score"] or -1),
            -float(row["fire_color_fraction"] or 0),
            str(row["review_id"]),
        ),
    )
    contact_paths = make_contact_sheets(review_sorted, args.output / "contact_sheets", prefix="dfs_negative_review")
    quarantine_review = [review_by_name[str(row["file_name"])] for row in canonical_rows if str(row["file_name"]) in review_by_name and str(row["quarantine_reasons"])]
    quarantine_contact_paths = make_contact_sheets(
        quarantine_review, args.output / "contact_sheets" / "quarantine", prefix="dfs_quarantine"
    )

    subtype_counts = Counter(str(row["negative_subtype"]) for row in negative_canonical)
    split_counts = {
        split: {
            "images": len(members),
            "components": len({str(row["component_id"]) for row in members}),
            "subtypes": dict(sorted(Counter(str(row["negative_subtype"]) for row in members).items())),
        }
        for split, members in pool_rows.items()
    }
    train_sha = {str(row["sha256"]) for row in pool_rows["train"]}
    stress_sha = {str(row["sha256"]) for row in pool_rows["stress"]}
    train_components = {str(row["component_id"]) for row in pool_rows["train"]}
    stress_components = {str(row["component_id"]) for row in pool_rows["stress"]}
    cross_phash_pairs = 0
    stress_tree = BKTree()
    for idx, row in enumerate(pool_rows["stress"]):
        stress_tree.add(int(str(row["phash64"]), 16), idx)
    for row in pool_rows["train"]:
        cross_phash_pairs += len(stress_tree.query(int(str(row["phash64"]), 16), PHASH_THRESHOLD))

    official_validation = {
        "members": len(official),
        "missing_images": 0,
        "sha256_mismatches": 0,
        "phash_mismatches": 0,
    }
    for official_row in official:
        official_path = args.official_images / official_row["file_name"]
        if not official_path.is_file():
            official_validation["missing_images"] += 1
            continue
        official_validation["sha256_mismatches"] += sha256_file(official_path) != official_row["sha256"]
        official_validation["phash_mismatches"] += phash64(official_path) != official_row["phash64"]
    official_validation["ok"] = all(
        official_validation[key] == 0
        for key in ("missing_images", "sha256_mismatches", "phash_mismatches")
    )

    summary: dict[str, object] = {
        "schema_version": 1,
        "protocol": "dfs_reliability_stage_a_20260829",
        "raw_root": str(dfs_root),
        "raw_data_modified": False,
        "phash_algorithm": "64-bit DCT pHash, 32x32 grayscale, top-left 8x8, median excluding DC",
        "phash_distance_gate": PHASH_THRESHOLD,
        "split_seed": SPLIT_SEED,
        "split_unit": "pHash connected component",
        "counts": {
            "images": len(rows),
            "xml_files": len(xml_by_stem),
            "raw_inventory_files": len(raw_inventory),
            "raw_inventory_bytes": sum(int(row["bytes"]) for row in raw_inventory),
            "decode_failures": sum(not bool(row["decode_ok"]) for row in rows),
            "xml_parse_failures": sum(not bool(row["xml_parse_ok"]) for row in rows),
            "candidate_positive_original": sum(int(row["image_label"]) == 1 for row in rows),
            "candidate_negative_original": sum(int(row["image_label"]) == 0 for row in rows),
            "exact_unique": len(canonical_rows),
            "exact_duplicate_copies": len(rows) - len(canonical_rows),
            "exact_duplicate_groups": sum(len(members) > 1 for members in sha_groups.values()),
            "exact_class_set_conflict_groups": len(conflict_rows),
            "exact_binary_label_conflict_groups": sum(int(row["quarantine_required"]) for row in conflict_rows),
            "out_of_bounds_boxes": sum(int(row["out_of_bounds_bbox_count"]) for row in rows),
            "out_of_bounds_images": sum(int(row["out_of_bounds_bbox_count"]) > 0 for row in rows),
            "tiny_boxes_lt_1pct": sum(int(row["tiny_bbox_count"]) for row in rows),
            "perceptual_components": len(ordered_components),
            "perceptual_non_singleton_components": sum(len(members) > 1 for members in ordered_components),
            "official_near_overlap_raw_files": len({str(row["dfs_file_name"]) for row in overlap_rows}),
            "official_near_overlap_exact_unique": len({str(row["dfs_sha256"]) for row in overlap_rows}),
            "official_near_overlap_pairs": len(overlap_rows),
            "deduplicated_candidate_negatives": len(negative_canonical),
            "negative_subtypes": dict(sorted(subtype_counts.items())),
            "quarantine_rows_all_copies": len(quarantine_rows),
            "negative_review_pending": sum(row["review_status"] == "pending_semantic_review" for row in review_rows),
            "negative_review_excluded_quarantine": sum(row["review_status"] == "excluded_quarantine" for row in review_rows),
            "n3_scored_negatives": len(scores),
            "n3_predicted_fire_at_screening_threshold": sum(score >= SEED23_SCREENING_THRESHOLD for score in scores.values()),
            "contact_sheets": len(contact_paths),
            "quarantine_contact_sheets": len(quarantine_contact_paths),
        },
        "provisional_splits": split_counts,
        "official_manifest_validation": official_validation,
        "isolation": {
            "sha256_cross_split_intersection": len(train_sha & stress_sha),
            "component_cross_split_intersection": len(train_components & stress_components),
            "phash_distance_le_4_cross_split_pairs": cross_phash_pairs,
            "official_overlap_excluded_from_training": all(
                int(row["training_allowed"]) == 0 for row in pool_rows["train"]
            ),
        },
        "release_gate": {
            "audit_computation_ok": True,
            "semantic_review_complete": False,
            "training_allowlist_released": False,
            "reason": "negative candidates require visible_fire/no_visible_fire/uncertain semantic review",
        },
        "manifest_sha256": hashes,
    }
    _write_json(args.output / "audit_summary.json", summary)
    config = {
        "schema_version": 1,
        "dfs_root": str(dfs_root),
        "official_manifest": str(args.official_manifest.resolve()),
        "official_images": str(args.official_images.resolve()),
        "score_model": str(args.score_model.resolve()) if args.score_model else None,
        "score_cache": str(args.score_cache.resolve()) if args.score_cache else None,
        "score_device": args.device if args.score_model and not args.score_cache else None,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "phash_threshold": PHASH_THRESHOLD,
        "split_seed": SPLIT_SEED,
        "holdout_fraction": HOLDOUT_FRACTION,
        "tiny_box_area_ratio": TINY_BOX_AREA_RATIO,
        "screening_threshold": SEED23_SCREENING_THRESHOLD,
    }
    _write_json(args.output / "build_config.json", config)
    _write_json(
        args.output / "training_allowlist.json",
        {
            "schema_version": 1,
            "released": False,
            "members": [],
            "reason": "semantic review is not complete; do not train from provisional pool manifests",
        },
    )
    artifact_rows: list[dict[str, object]] = []
    for path in sorted((item for item in args.output.rglob("*") if item.is_file()), key=lambda item: item.as_posix().casefold()):
        artifact_rows.append({
            "relative_path": path.relative_to(args.output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    _write_csv(
        args.output / "artifact_inventory.csv",
        ("relative_path", "bytes", "sha256"),
        artifact_rows,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def atomic_build(args: argparse.Namespace) -> dict[str, object]:
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"output already exists; refusing to overwrite: {output}")
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    original_output = args.output
    args.output = temp
    try:
        summary = build(args)
        os.replace(temp, output)
        args.output = original_output
        return summary
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        args.output = original_output
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dfs-root", type=Path, default=DEFAULT_DFS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--official-manifest", type=Path, default=DEFAULT_OFFICIAL_MANIFEST)
    parser.add_argument("--official-images", type=Path, default=DEFAULT_OFFICIAL_IMAGES)
    parser.add_argument("--score-model", type=Path, default=DEFAULT_SCORE_MODEL)
    parser.add_argument("--score-cache", type=Path, help="reuse n3_seed23_score from an existing negative_review.csv")
    parser.add_argument("--no-score", action="store_true", help="skip local N3 seed23 candidate scoring")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.no_score:
        args.score_model = None
    if not args.official_manifest.is_file():
        raise FileNotFoundError(args.official_manifest)
    if not args.official_images.is_dir():
        raise FileNotFoundError(args.official_images)
    atomic_build(args)


if __name__ == "__main__":
    main()
