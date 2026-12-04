"""7-step Indoor clean pipeline orchestrator.

Spec: ``docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`` §2.

Pure stdlib + Pillow (only for dHash). Never torch / ultralytics / transformers.

Public surface:

* :func:`build_clean_manifests` — full pipeline returning a
  :class:`PipelineResult` carrying the train/holdout manifest rows,
  quarantined rows, near-dup clusters, dedup log, summary dict, and
  manifest SHA-256s.
* :class:`PipelineResult` — dataclass with the artefacts.
* :class:`PipelineError` — raised for any fail-closed condition.

The pipeline is fail-closed: any guard failure raises immediately and
no output directory is created. The function never reads forbidden
pools (blind / lockbox / OpenFire / stress_blind) and never opens a
``*.pt`` model file.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

from scripts.indoor_clean.dhash import dhash64, is_near_duplicate
from scripts.indoor_clean.family import FamilyMember, pick_canonical
from scripts.indoor_clean.labels import (
    CLASS_FIRE,
    QUARANTINE,
    YoloBox,
    YoloLabelError,
    image_level_label,
    parse_yolo_label,
    rewrite_yolo_label,
)
from scripts.indoor_clean.manifest import ManifestRow, write_manifest_csv, write_split_summary
from scripts.indoor_clean.safety import ForbiddenPathRefused, UnsafePathRefused, guard_root, scan_for_forbidden
from scripts.indoor_clean.sha import stream_sha256
from scripts.indoor_clean.source_id import parse_roboflow_stem
from scripts.indoor_clean.split import assign_split


IMAGE_EXT = ".jpg"
LABEL_EXT = ".txt"


class PipelineError(RuntimeError):
    """Raised when any guard rejects the input or output paths."""


@dataclass
class PipelineResult:
    """Outcome of :func:`build_clean_manifests`."""

    train_rows: list[ManifestRow] = field(default_factory=list)
    holdout_rows: list[ManifestRow] = field(default_factory=list)
    quarantined: list[ManifestRow] = field(default_factory=list)
    near_dup_clusters: list[list[str]] = field(default_factory=list)
    dedup_log: list[dict[str, Any]] = field(default_factory=list)
    train_manifest_sha256: str = ""
    holdout_manifest_sha256: str = ""
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def total_canonical(self) -> int:
        return len(self.train_rows) + len(self.holdout_rows)

    @property
    def total_quarantined(self) -> int:
        return len(self.quarantined)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _list_split(root: Path) -> list[tuple[Path, Path]]:
    """Pair each ``*.jpg`` under *root* with its sibling ``*.txt`` label.

    The YOLO export layout is ``<split>/images/<stem>.jpg`` paired with
    ``<split>/labels/<stem>.txt``. We assume *root* points at the images
    directory; the label path swaps ``images`` → ``labels``.
    """
    pairs: list[tuple[Path, Path]] = []
    images_dir = root
    labels_dir = images_dir.parent / "labels"
    for jpg in sorted(images_dir.glob(f"*{IMAGE_EXT}")):
        if not jpg.is_file():
            continue
        txt = labels_dir / (jpg.stem + LABEL_EXT)
        if not txt.is_file():
            raise PipelineError(f"missing label for {jpg}")
        pairs.append((jpg, txt))
    return pairs


def _image_metadata(path: Path) -> tuple[int, int, int]:
    """Return ``(width, height, byte_size)`` for *path*.

    ``can_open`` is reported separately by the caller; here we attempt
    the open but treat failures as ``(0, 0, byte_size)`` so the pipeline
    can keep scanning.
    """
    byte_size = path.stat().st_size
    try:
        with Image.open(path) as img:
            img.verify()
        # After verify() the image handle is unusable; reopen briefly to read size.
        with Image.open(path) as img2:
            return int(img2.width), int(img2.height), byte_size
    except (UnidentifiedImageError, OSError, ValueError):
        return 0, 0, byte_size


def _label_boxes(text: str) -> list[YoloBox]:
    try:
        return parse_yolo_label(text)
    except YoloLabelError as exc:
        raise PipelineError(f"label parse failed: {exc}") from exc


def build_clean_manifests(
    *,
    source_pool: str,
    train_out: str,
    holdout_out: str,
    salt: str,
    cross_sha_pool: Sequence[str] = (),
    dry_run: bool = False,
) -> PipelineResult:
    """Run the 7-step pipeline and return its artefact bundle.

    When *dry_run* is True, the function performs every read-only step
    but does not write any training or holdout output. It still emits
    a :class:`PipelineResult` with all in-memory artefacts so the
    caller can report on the projected run.

    Raises :class:`PipelineError` for any fail-closed condition.
    """
    pool_path = Path(guard_root(source_pool, allowed_roots=(source_pool,)))
    train_path = Path(guard_root(train_out, allowed_roots=()))
    holdout_path = Path(guard_root(holdout_out, allowed_roots=()))

    if not pool_path.exists() or not pool_path.is_dir():
        raise PipelineError(f"source_pool not found: {pool_path}")
    # Output directories are tolerated to already exist: the pipeline
    # uses ``exist_ok=True`` for image/label subdirs and overwrites
    # manifest + summary files cleanly. This makes the run idempotent
    # so partial writes can be resumed without a manual cleanup.

    # Step 1 + 2 + 4 + 5: scan every split, parse source_id, hash, label.
    raw_records: list[dict[str, Any]] = []
    for split_name in ("train", "valid", "test"):
        split_root = pool_path / split_name / "images"
        if not split_root.is_dir():
            continue
        for jpg, txt in _list_split(split_root):
            sid = parse_roboflow_stem(jpg.stem)
            boxes = _label_boxes(txt.read_text(encoding="utf-8"))
            sha = stream_sha256(jpg)
            dhash = dhash64(jpg)
            width, height, byte_size = _image_metadata(jpg)
            can_open = width > 0 and height > 0
            label = image_level_label(boxes)
            raw_records.append({
                "path": str(jpg),
                "label_path": str(txt),
                "source_id": sid.family_id,
                "full32": sid.full32,
                "boxes": boxes,
                "sha256": sha,
                "dhash64": dhash,
                "width": width,
                "height": height,
                "byte_size": byte_size,
                "can_open": can_open,
                "label_valid": True,
                "image_level": label,
                "origin_split": split_name,
            })

    # Cross-pool exact SHA collision guard (Step 4).
    if cross_sha_pool:
        for pool_dir in cross_sha_pool:
            try:
                pool_norm = guard_root(pool_dir, allowed_roots=(pool_dir,))
            except (ForbiddenPathRefused, UnsafePathRefused) as exc:
                raise PipelineError(f"cross_sha_pool refused: {exc}") from exc
            for path in Path(pool_norm).rglob("*"):
                if not path.is_file():
                    continue
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
                    continue
                try:
                    other_sha = stream_sha256(path)
                except OSError:
                    continue
                for rec in raw_records:
                    if rec["sha256"] == other_sha:
                        raise PipelineError(
                            f"cross-pool SHA-256 collision: {rec['path']} <-> {path}"
                        )

    # Step 1 (intra-pool exact SHA dedup) + Step 3 (dHash near-dup clusters).
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_records:
        by_sha[rec["sha256"]].append(rec)

    dedup_log: list[dict[str, Any]] = []
    # SHA duplicates
    for sha, group in by_sha.items():
        if len(group) > 1:
            members = [
                FamilyMember(
                    path=rec["path"], can_open=rec["can_open"], label_valid=rec["label_valid"],
                    has_fire=any(b.cls == CLASS_FIRE for b in rec["boxes"]),
                    width=rec["width"], height=rec["height"], byte_size=rec["byte_size"],
                )
                for rec in group
            ]
            canonical_path = pick_canonical(members)
            for rec in group:
                if rec["path"] != canonical_path:
                    rec["_dedup_reason"] = "sha_duplicate"
                    dedup_log.append({
                        "reason": "sha_duplicate",
                        "removed_path": rec["path"],
                        "canonical_path": canonical_path,
                    })

    # Filter out sha-dedup losers before dHash clustering.
    pre_dedup = [rec for rec in raw_records if "_dedup_reason" not in rec]

    # Step 3: dHash64 clustering with hamming ≤ 4.
    # We use a simple single-link approach over the SHA-dedup survivors.
    clusters: list[list[dict[str, Any]]] = []
    for rec in pre_dedup:
        merged = False
        for cluster in clusters:
            representative = cluster[0]
            if is_near_duplicate(rec["dhash64"], representative["dhash64"], threshold=4):
                cluster.append(rec)
                merged = True
                break
        if not merged:
            clusters.append([rec])

    near_dup_clusters: list[list[str]] = []
    survivors: list[dict[str, Any]] = []
    for cluster in clusters:
        paths_in_cluster = [rec["path"] for rec in cluster]
        if len(cluster) > 1:
            near_dup_clusters.append(paths_in_cluster)
        members = [
            FamilyMember(
                path=rec["path"], can_open=rec["can_open"], label_valid=rec["label_valid"],
                has_fire=any(b.cls == CLASS_FIRE for b in rec["boxes"]),
                width=rec["width"], height=rec["height"], byte_size=rec["byte_size"],
            )
            for rec in cluster
        ]
        canonical_path = pick_canonical(members)
        for rec in cluster:
            if rec["path"] == canonical_path:
                survivors.append(rec)
            else:
                rec["_dedup_reason"] = "dhash_near_dup"
                dedup_log.append({
                    "reason": "dhash_near_dup",
                    "removed_path": rec["path"],
                    "canonical_path": canonical_path,
                })

    # Step 5: image-level labelling + quarantine routing.
    canonical_rows: list[ManifestRow] = []
    quarantined: list[ManifestRow] = []
    for rec in survivors:
        label = rec["image_level"]
        if label == QUARANTINE or not rec["can_open"]:
            quarantined.append(ManifestRow(
                relative_path=f"quarantine/{Path(rec['path']).name}",
                sha256=rec["sha256"],
                dhash64=rec["dhash64"],
                label=label,
                source_id=rec["source_id"],
                family="indoor",
                split="quarantine",
                width=rec["width"],
                height=rec["height"],
                box_count=len(rec["boxes"]),
                full32=rec["full32"],
            ))
            continue
        rel = f"images/{rec['source_id']}__{rec['sha256'][:12]}{IMAGE_EXT}"
        canonical_rows.append(ManifestRow(
            relative_path=rel,
            sha256=rec["sha256"],
            dhash64=rec["dhash64"],
            label=int(label),
            source_id=rec["source_id"],
            family="indoor",
            split="",  # assigned below
            width=rec["width"],
            height=rec["height"],
            box_count=len(rec["boxes"]),
            full32=rec["full32"],
        ))

    # Step 7: deterministic 80/20 family-group split.
    source_ids = sorted({row.source_id for row in canonical_rows})
    splits = assign_split(source_ids, salt=salt)
    train_rows: list[ManifestRow] = []
    holdout_rows: list[ManifestRow] = []
    for row in canonical_rows:
        new_split = splits.get(row.source_id, "train")
        new_row = ManifestRow(
            relative_path=row.relative_path,
            sha256=row.sha256,
            dhash64=row.dhash64,
            label=row.label,
            source_id=row.source_id,
            family=row.family,
            split=new_split,
            width=row.width,
            height=row.height,
            box_count=row.box_count,
            full32=row.full32,
        )
        if new_split == "train":
            train_rows.append(new_row)
        else:
            holdout_rows.append(new_row)

    # Build summary + manifest SHAs.
    counts = {
        "train": len(train_rows),
        "holdout": len(holdout_rows),
        "quarantine": len(quarantined),
        "total_raw": len(raw_records),
        "sha_dedup": sum(1 for d in dedup_log if d["reason"] == "sha_duplicate"),
        "dhash_dedup": sum(1 for d in dedup_log if d["reason"] == "dhash_near_dup"),
    }
    result = PipelineResult(
        train_rows=train_rows,
        holdout_rows=holdout_rows,
        quarantined=quarantined,
        near_dup_clusters=near_dup_clusters,
        dedup_log=dedup_log,
    )

    if dry_run:
        # Still emit SHA-256s of the would-be manifests.
        train_sha = _dry_manifest_sha(train_rows)
        holdout_sha = _dry_manifest_sha(holdout_rows)
    else:
        # Use ``exist_ok=True`` so re-running the pipeline over a partial
        # output directory is idempotent — image bytes are bit-identical
        # on re-write, and the manifest / summary files always get
        # overwritten cleanly.
        train_path.mkdir(parents=True, exist_ok=True)
        (train_path / "images").mkdir(parents=True, exist_ok=True)
        (train_path / "labels").mkdir(parents=True, exist_ok=True)
        holdout_path.mkdir(parents=True, exist_ok=True)
        (holdout_path / "images").mkdir(parents=True, exist_ok=True)
        (holdout_path / "labels").mkdir(parents=True, exist_ok=True)
        train_sha, _ = write_manifest_csv(train_path / "manifest.csv", train_rows)
        holdout_sha, _ = write_manifest_csv(holdout_path / "manifest.csv", holdout_rows)
        _write_yolo_data_yaml(train_path)
        _write_yolo_data_yaml(holdout_path)
        _copy_images_and_labels(train_path, pool_path, train_rows)
        _copy_images_and_labels(holdout_path, pool_path, holdout_rows)
        _write_quarantine_and_dedup(
            train_path, quarantined, dedup_log, near_dup_clusters,
        )

    result.train_manifest_sha256 = train_sha
    result.holdout_manifest_sha256 = holdout_sha
    result.summary = write_split_summary(
        _summary_path(train_path, holdout_path, dry_run=dry_run),
        source_pool=str(pool_path),
        salt=salt,
        extracted_at_utc=_utc_now_iso(),
        counts=counts,
        train_rows=train_rows,
        holdout_rows=holdout_rows,
        train_manifest_sha256=train_sha,
        holdout_manifest_sha256=holdout_sha,
        quarantined=quarantined,
        near_dup_clusters=near_dup_clusters,
        dedup_log=dedup_log,
    )

    return result


def _dry_manifest_sha(rows: Iterable[ManifestRow]) -> str:
    """Compute the SHA-256 that the manifest CSV would have in dry-run mode."""
    from scripts.indoor_clean.manifest import build_csv_line
    sorted_rows = sorted(rows, key=lambda r: r.relative_path)
    body = "\n".join([",".join(__import__("scripts.indoor_clean.manifest", fromlist=["CSV_HEADER"]).CSV_HEADER)] + [build_csv_line(r) for r in sorted_rows]) + "\n"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _summary_path(train_path: Path, holdout_path: Path, *, dry_run: bool) -> Path:
    if dry_run:
        # Caller is responsible for capturing the summary dict; we still
        # need a path to satisfy write_split_summary's contract, so use
        # the first train path's parent (likely a tmp dir in tests).
        return train_path.parent / "split_summary.json"
    return train_path.parent / "split_summary.json"


def _write_yolo_data_yaml(out_dir: Path) -> None:
    body = (
        "path: .\n"
        "train: images\n"
        "nc: 1\n"
        "names: ['fire']\n"
    )
    (out_dir / "data.yaml").write_text(body, encoding="utf-8")


def _copy_images_and_labels(
    out_dir: Path,
    pool_path: Path,
    rows: Sequence[ManifestRow],
) -> None:
    for row in rows:
        # Original jpg path inside the source pool (train|valid|test/images).
        src_jpg = _locate_original_jpg(pool_path, row.sha256)
        if src_jpg is None:
            raise PipelineError(
                f"could not locate original jpg for SHA {row.sha256[:12]}"
            )
        # The YOLO export layout is ``<split>/images/<stem>.jpg`` paired
        # with ``<split>/labels/<stem>.txt``. Mirror that here.
        src_txt = src_jpg.parent.parent / "labels" / (src_jpg.stem + LABEL_EXT)
        boxes = parse_yolo_label(src_txt.read_text(encoding="utf-8"))
        rewritten = rewrite_yolo_label(boxes)
        # The relative_path already names the canonical jpg; mirror it.
        dst_jpg = out_dir / row.relative_path
        dst_txt = dst_jpg.parent.parent / "labels" / (dst_jpg.stem + LABEL_EXT)
        dst_jpg.parent.mkdir(parents=True, exist_ok=True)
        dst_txt.parent.mkdir(parents=True, exist_ok=True)
        dst_jpg.write_bytes(src_jpg.read_bytes())
        if rewritten:
            dst_txt.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
        else:
            dst_txt.write_text("", encoding="utf-8")


def _locate_original_jpg(pool_path: Path, sha256: str) -> Path | None:
    for split_name in ("train", "valid", "test"):
        split_root = pool_path / split_name / "images"
        if not split_root.is_dir():
            continue
        for jpg in split_root.glob(f"*{IMAGE_EXT}"):
            try:
                if stream_sha256(jpg) == sha256:
                    return jpg
            except OSError:
                continue
    return None


def _write_quarantine_and_dedup(
    train_path: Path,
    quarantined: Sequence[ManifestRow],
    dedup_log: Sequence[Mapping[str, Any]],
    near_dup_clusters: Sequence[Sequence[str]],
) -> None:
    import json as _json
    (train_path / "quarantine.json").write_text(
        _json.dumps([_row_to_dict(r) for r in quarantined], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (train_path / "dedup_log.json").write_text(
        _json.dumps(list(dedup_log), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (train_path / "near_dup_clusters.json").write_text(
        _json.dumps([list(c) for c in near_dup_clusters], indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _row_to_dict(row: ManifestRow) -> dict[str, Any]:
    return {
        "relative_path": row.relative_path,
        "sha256": row.sha256,
        "dhash64": row.dhash64,
        "label": row.label,
        "source_id": row.source_id,
        "family": row.family,
        "split": row.split,
        "imgsz": f"{row.width}x{row.height}",
        "box_count": row.box_count,
        "full32": row.full32,
    }


__all__ = [
    "PipelineError",
    "PipelineResult",
    "build_clean_manifests",
]
