"""Indoor clean builder review ledger (§7.6.5 item 1 + §7.6.6 item 6).

A review ledger is a CSV/JSON record of every Indoor image anomaly or
conflict that requires a traceable reviewer decision BEFORE Indoor v2 manifest is
published. The ledger's records are the input to the per-cluster
canonical selection and the train/holdout split.

Per §7.6.5 item 1, the ledger must at minimum cover:
  - every smoke-only image (2376 raw rows after the 2026-08-09 mapping correction),
  - visually-fire-suspect rows,
  - tiny fire bbox rows,
  - out-of-bounds bbox rows (the prior v1 audit found 87),
  - same stem conflicts,
  - pHash and dHash conflicts,
  - cross-corpus near-duplicate conflicts.

Per §7.6.6 item 2, out-of-bounds bounding boxes are NOT auto-rewritten;
the reviewer (human or autonomous agent) must choose one of:
  - ``clip`` (re-clip to image bounds; record old_value / new_value),
  - ``relabel`` (change the bbox class; record both),
  - ``quarantine`` (drop the sample from v2; tag ``review_status``).

Per §7.6.6 item 6, every ledger entry MUST carry a terminal
``review_status`` ∈ {accepted, rejected, quarantine,
duplicate_confirmed} BEFORE it can enter the v2 manifest. Records
without a terminal status are NOT eligible.

The module is pure stdlib (csv + json + dataclasses + datetime
+ pathlib). Forbidden-path discipline (CLAUDE.md §2) is enforced on
read: a ledger path that contains a blind/lockbox/openfire token is
refused by ``read_csv`` / ``read_json``.
"""
from __future__ import annotations

import csv
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# -- canonical statuses (§7.6.6 item 6) --------------------------------------

REVIEW_STATUSES: frozenset[str] = frozenset({
    "accepted",
    "rejected",
    "quarantine",
    "duplicate_confirmed",
})

# -- issue categories (§7.6.5 item 1) ----------------------------------------

ISSUE_CATEGORIES: frozenset[str] = frozenset({
    "smoke_only_no_fire_review",
    "visual_fire_suspect_review",
    "tiny_fire_bbox_review",
    "out_of_bounds_bbox_review",
    "same_stem_conflict",
    "phash_dhash_conflict",
    "dhash_conflict",
    "phash_conflict",
    "cross_corpus_near_duplicate",
    "label_conflict_fire_vs_smoke",
    "duplicate_confirmed",
    "manifest_audit_pending",
})

# -- forbidden-path tokens (CLAUDE.md §2 / §11) -----------------------------

_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "blind_val_v1",
    "blind_val_v2",
    "lockbox",
    "openfire",
)


def _check_forbidden_token(path: Path) -> None:
    """Refuse to read *path* if any token segment matches a forbidden
    pool. The check is segment-aware (case-insensitive substring per
    path part) — same rule as
    :mod:`scripts.review_yolo_lineage_audit._find_forbidden_token`."""
    segs = str(path).replace("\\", "/").casefold().split("/")
    for segment in segs:
        for token in _FORBIDDEN_TOKENS:
            if token in segment:
                raise ValueError(
                    f"refusing review-ledger path containing forbidden "
                    f"token segment={segment!r}; matches token={token!r}"
                )


# -- record ----------------------------------------------------------------


@dataclass(frozen=True)
class ReviewRecord:
    """One row of the review ledger.

    Required fields:

    - ``record_id``: stable opaque identifier (uuid-like or
      ``r001`` ... ``rNNN``). Used as the primary key in JSON and CSV.
    - ``subject_stem``: the source stem the decision applies to.
    - ``subject_sha256``: 64-hex content SHA at decision time. The
      manifest layer validates the v2 sample content SHA matches what
      was reviewed.
    - ``issue_category``: one of :data:`ISSUE_CATEGORIES`.
    - ``review_status``: terminal status ∈ :data:`REVIEW_STATUSES`
      (enforced at construction).
    - ``reviewer``: opaque reviewer identifier (human name or agent id).
    - ``recorded_at``: ISO-8601 UTC timestamp at decision time.
    - ``rationale``: free-text justification, required (non-empty).
    - ``old_value``: optional. For bbox / label changes, the pre-
      decision value; otherwise ``None``.
    - ``new_value``: optional. The post-decision value; otherwise
      ``None``.
    """

    record_id: str
    subject_stem: str
    subject_sha256: str
    issue_category: str
    review_status: str
    reviewer: str
    recorded_at: str
    rationale: str
    old_value: Any = None
    new_value: Any = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError(
                f"record_id must be a non-empty string, got {self.record_id!r}"
            )
        if not isinstance(self.subject_stem, str) or not self.subject_stem.strip():
            raise ValueError("subject_stem must be a non-empty string")
        if not isinstance(self.reviewer, str) or not self.reviewer.strip():
            raise ValueError("reviewer must be a non-empty string")
        if not isinstance(self.recorded_at, str) or not self.recorded_at.strip():
            raise ValueError("recorded_at must be an ISO-8601 UTC timestamp")
        try:
            recorded = datetime.fromisoformat(
                self.recorded_at.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                f"recorded_at must be an ISO-8601 timestamp, got "
                f"{self.recorded_at!r}"
            ) from exc
        if recorded.tzinfo is None or recorded.utcoffset() != timezone.utc.utcoffset(recorded):
            raise ValueError("recorded_at must include the UTC timezone")
        if self.issue_category not in ISSUE_CATEGORIES:
            raise ValueError(
                f"issue_category={self.issue_category!r} not in canonical "
                f"set: {sorted(ISSUE_CATEGORIES)!r}"
            )
        if self.review_status not in REVIEW_STATUSES:
            raise ValueError(
                f"review_status={self.review_status!r} not in canonical "
                f"set: {sorted(REVIEW_STATUSES)!r}"
            )
        if not isinstance(self.rationale, str) or not self.rationale.strip():
            raise ValueError(
                "rationale must be a non-empty string"
            )
        if not isinstance(self.subject_sha256, str) or len(self.subject_sha256) != 64:
            raise ValueError(
                f"subject_sha256 must be a 64-hex-char string, got "
                f"{self.subject_sha256!r}"
            )
        try:
            int(self.subject_sha256, 16)
        except ValueError as exc:
            raise ValueError(
                f"subject_sha256 is not hex: {self.subject_sha256!r}"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # extras is a Mapping inside dataclass.asdict; preserve as-is
        # but ensure flat-top-level keys are present at the front so
        # downstream readers can index them by name without searching.
        return d


# -- CSV schema -------------------------------------------------------------

CSV_FIELDS: tuple[str, ...] = (
    "record_id",
    "subject_stem",
    "subject_sha256",
    "issue_category",
    "review_status",
    "reviewer",
    "recorded_at",
    "rationale",
    "old_value_json",
    "new_value_json",
    "extras_json",
)


def _json_or_empty(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _parse_or_none(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Backwards-compatible: store as raw string in a wrapper so
        # the JSON round-trip is lossless even if a writer leaked
        # non-JSON into the field.
        return {"_raw_string": text}


def write_csv(
    records: Sequence[ReviewRecord],
    path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(path)
    _check_forbidden_token(path)
    _validate_unique_records(records)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"refuse to overwrite existing review ledger at {path!r}; "
            f"pass overwrite=True to overwrite"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for r in records:
            writer.writerow({
                "record_id": r.record_id,
                "subject_stem": r.subject_stem,
                "subject_sha256": r.subject_sha256,
                "issue_category": r.issue_category,
                "review_status": r.review_status,
                "reviewer": r.reviewer,
                "recorded_at": r.recorded_at,
                "rationale": r.rationale,
                "old_value_json": _json_or_empty(r.old_value),
                "new_value_json": _json_or_empty(r.new_value),
                "extras_json": _json_or_empty(dict(r.extras)),
            })


def read_csv(path: Path) -> list[ReviewRecord]:
    path = Path(path)
    _check_forbidden_token(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such ledger file: {path!r}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(CSV_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"review ledger CSV at {path!r} is missing columns: "
                f"{sorted(missing)!r}"
            )
        out: list[ReviewRecord] = []
        for row in reader:
            extras_raw = _parse_or_none(row.get("extras_json", ""))
            extras: dict[str, Any] = (
                extras_raw if isinstance(extras_raw, dict) and "extras" not in extras_raw else {}
            )
            # If a writer leaked ``{"_raw_string": ...}`` as a non-None
            # payload, surface it back as an extras entry under a
            # known key so no info is lost.
            if isinstance(extras_raw, dict) and "_raw_string" in extras_raw:
                extras["_raw_string_extras"] = extras_raw["_raw_string"]
            out.append(ReviewRecord(
                record_id=row["record_id"],
                subject_stem=row["subject_stem"],
                subject_sha256=row["subject_sha256"],
                issue_category=row["issue_category"],
                review_status=row["review_status"],
                reviewer=row["reviewer"],
                recorded_at=row["recorded_at"],
                rationale=row["rationale"],
                old_value=_parse_or_none(row.get("old_value_json", "")),
                new_value=_parse_or_none(row.get("new_value_json", "")),
                extras=extras,
            ))
        _validate_unique_records(out)
        return out


# -- JSON schema -----------------------------------------------------------


def write_json(
    records: Sequence[ReviewRecord],
    path: Path,
    *,
    overwrite: bool = False,
) -> None:
    path = Path(path)
    _check_forbidden_token(path)
    _validate_unique_records(records)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"refuse to overwrite existing review ledger at {path!r}; "
            f"pass overwrite=True to overwrite"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "records": [r.to_dict() for r in records],
    }
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def read_json(path: Path) -> list[ReviewRecord]:
    path = Path(path)
    _check_forbidden_token(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such ledger file: {path!r}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"review ledger JSON at {path!r} must be an object at the root"
        )
    if payload.get("schema_version") != 1:
        raise ValueError(
            f"review ledger JSON at {path!r} has unknown schema_version: "
            f"{payload.get('schema_version')!r}"
        )
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise ValueError(
            f"review ledger JSON at {path!r} has no `records` list"
        )
    out: list[ReviewRecord] = []
    for entry in raw_records:
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"review ledger JSON at {path!r} has a non-object record: {entry!r}"
            )
        extras = entry.get("extras") or {}
        if not isinstance(extras, Mapping):
            extras = {}
        out.append(ReviewRecord(
            record_id=entry["record_id"],
            subject_stem=entry["subject_stem"],
            subject_sha256=entry["subject_sha256"],
            issue_category=entry["issue_category"],
            review_status=entry["review_status"],
            reviewer=entry["reviewer"],
            recorded_at=entry["recorded_at"],
            rationale=entry["rationale"],
            old_value=entry.get("old_value"),
            new_value=entry.get("new_value"),
            extras=dict(extras),
        ))
    _validate_unique_records(out)
    return out


# -- eligibility filter (§7.6.6 item 6) ------------------------------------


def terminal_records(
    records: Iterable[ReviewRecord],
) -> list[ReviewRecord]:
    """Return only records whose ``review_status`` is terminal (i.e.
    ∈ :data:`REVIEW_STATUSES`). All incoming records SHOULD already
    be terminal by construction; this helper is the manifest
    builder's last-line guard, not a data-quality repair."""
    return [r for r in records if r.review_status in REVIEW_STATUSES]


def _validate_unique_records(records: Sequence[ReviewRecord]) -> None:
    """Reject duplicate record ids before a ledger is persisted or used."""
    seen: set[str] = set()
    for record in records:
        if record.record_id in seen:
            raise ValueError(f"duplicate review record_id: {record.record_id!r}")
        seen.add(record.record_id)


# -- stamping helper -------------------------------------------------------


def new_record_id(prefix: str = "r") -> str:
    """Return a fresh, time-sortable id with a collision-resistant suffix."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("record id prefix must be a non-empty string")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{prefix}{ts}{uuid.uuid4().hex[:8]}"


__all__ = [
    "REVIEW_STATUSES",
    "ISSUE_CATEGORIES",
    "CSV_FIELDS",
    "ReviewRecord",
    "write_csv",
    "read_csv",
    "write_json",
    "read_json",
    "terminal_records",
    "new_record_id",
]
