"""审计 blind_val_v2 候选与历史训练/评估图像之间的泄漏风险。"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

try:
    from scripts.build_validation_exclusion_index import dhash64_file, sha256_file
except ModuleNotFoundError:  # 兼容 python scripts/audit_blind_val_candidates.py
    from build_validation_exclusion_index import dhash64_file, sha256_file


AUDIT_FIELDS = [
    "audit_sha256",
    "external_exact_matches",
    "external_exact_source",
    "external_exact_path",
    "internal_exact_copies",
    "internal_nearest_dhash_distance",
    "internal_nearest_candidate_id",
    "internal_nearest_path",
    "nearest_dhash_distance",
    "nearest_dhash_source",
    "nearest_dhash_path",
    "leakage_status",
    "leakage_eligible",
]


class AuditError(RuntimeError):
    """审计 fail-fast 异常：候选违反盲集/锁箱硬约束时抛出。"""


def _truthy(value) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _falsey(value) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"0", "false", "no", "n", "f"}


def validate_candidate_invariants(rows: list[dict]) -> None:
    """对 raw 候选做 fail-fast 校验：

    1. 预留给 lockbox 的 source_id 必须完整预留，不得混入 dev 或空白行。
    2. lockbox 行必须声明未被模型排序、非合成且未被现有模型探测。

    候选来源的 path_patterns 可以指向任意正常采集目录；输出目录的物理隔离
    由 build_blind_val_v2.py 根据实际 custodian_dir 校验。
    """
    rows_by_source: dict[str, list[tuple[int, dict]]] = {}
    for index, row in enumerate(rows, start=2):
        source_id = str(row.get("source_id", "")).strip()
        if source_id:
            rows_by_source.setdefault(source_id, []).append((index, row))

    for source_id, source_rows in rows_by_source.items():
        reserved_values = {
            str(row.get("reserved_split", "")).strip() for _, row in source_rows
        }
        if "lockbox" in reserved_values and reserved_values != {"lockbox"}:
            raise AuditError(
                f"source_id={source_id!r} 同时包含 lockbox 与 dev/空白 reserved_split；"
                "预留锁箱时必须完整保留整个来源。"
            )

    for index, row in enumerate(rows, start=2):
        reserved = str(row.get("reserved_split", "")).strip()
        if reserved != "lockbox":
            continue
        if not _truthy(row.get("lockbox_unranked")):
            raise AuditError(
                f"第 {index} 行 reserved_split=lockbox 但 lockbox_unranked=false；"
                "项目方已按模型排过序，禁止继续使用，请剔除或新建盲划分子集。"
            )
        if not _falsey(row.get("synthetic_aug")):
            raise AuditError(
                f"第 {index} 行 reserved_split=lockbox 时 synthetic_aug 必须显式为 false；"
                "合成或未声明来源不得进入锁箱。"
            )
        if not _truthy(row.get("no_model_probing")):
            raise AuditError(
                f"第 {index} 行 reserved_split=lockbox 但 no_model_probing=false；"
                "锁箱来源不得先用现有模型筛选或排序。"
            )


def resolve_source_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (manifest_path.parent / path).resolve()


def load_perceptual_references(connection: sqlite3.Connection) -> list[tuple[int, str, str]]:
    rows = connection.execute(
        """
        SELECT dhash64, MIN(source_id), MIN(path)
        FROM images
        WHERE dhash64 IS NOT NULL
        GROUP BY dhash64
        """
    ).fetchall()
    return [(int(row[0], 16), str(row[1]), str(row[2])) for row in rows]


def audit_candidates(
    input_path: Path,
    index_path: Path,
    output_path: Path,
    near_threshold: int = 4,
) -> dict:
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "source_path" not in rows[0]:
        raise ValueError("候选 CSV 为空或缺少 source_path 字段。")

    validate_candidate_invariants(rows)

    connection = sqlite3.connect(index_path)
    references = load_perceptual_references(connection)
    prepared = []
    for row in rows:
        path = resolve_source_path(row.get("source_path", ""), input_path)
        item = {"row": row, "path": path, "error": "", "sha256": "", "dhash64": ""}
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            item["sha256"] = sha256_file(path)
            item["dhash64"] = dhash64_file(path)
        except Exception as exc:
            item["error"] = str(exc)
        prepared.append(item)

    internal_counts = Counter(item["sha256"] for item in prepared if item["sha256"])
    output_rows = []
    status_counts = Counter()
    for item_index, item in enumerate(prepared):
        row = dict(item["row"])
        digest = item["sha256"]
        internal_best: tuple[int, int] | None = None
        if item["dhash64"]:
            candidate_hash = int(item["dhash64"], 16)
            for other_index, other in enumerate(prepared):
                if other_index == item_index or not other["dhash64"]:
                    continue
                distance = (candidate_hash ^ int(other["dhash64"], 16)).bit_count()
                if internal_best is None or distance < internal_best[0]:
                    internal_best = (distance, other_index)
        internal_nearest_distance = internal_best[0] if internal_best else ""
        internal_nearest_id = (
            prepared[internal_best[1]]["row"].get("candidate_id", "") if internal_best else ""
        )
        internal_nearest_path = str(prepared[internal_best[1]]["path"]) if internal_best else ""
        if item["error"]:
            exact_count = 0
            exact_source = exact_path = ""
            nearest_distance = ""
            nearest_source = nearest_path = ""
            status = "error"
        else:
            exact_count = connection.execute(
                "SELECT COUNT(*) FROM images WHERE sha256=?", (digest,)
            ).fetchone()[0]
            exact = connection.execute(
                "SELECT source_id, path FROM images WHERE sha256=? ORDER BY source_id, path LIMIT 1",
                (digest,),
            ).fetchone()
            exact_source, exact_path = (str(exact[0]), str(exact[1])) if exact else ("", "")

            candidate_hash = int(item["dhash64"], 16)
            best: tuple[int, str, str] | None = None
            for reference_hash, source_id, reference_path in references:
                distance = (candidate_hash ^ reference_hash).bit_count()
                if best is None or distance < best[0]:
                    best = (distance, source_id, reference_path)
                    if distance == 0:
                        break
            nearest_distance = best[0] if best else ""
            nearest_source = best[1] if best else ""
            nearest_path = best[2] if best else ""

            if exact_count:
                status = "rejected_external_exact"
            elif internal_counts[digest] > 1:
                status = "rejected_internal_exact"
            elif best and best[0] <= near_threshold:
                status = "manual_near_review"
            elif internal_best and internal_best[0] <= near_threshold:
                status = "manual_internal_near_review"
            else:
                status = "eligible"

        status_counts[status] += 1
        row.update({
            "audit_sha256": digest,
            "external_exact_matches": exact_count,
            "external_exact_source": exact_source,
            "external_exact_path": exact_path,
            "internal_exact_copies": internal_counts.get(digest, 0),
            "internal_nearest_dhash_distance": internal_nearest_distance,
            "internal_nearest_candidate_id": internal_nearest_id,
            "internal_nearest_path": internal_nearest_path,
            "nearest_dhash_distance": nearest_distance,
            "nearest_dhash_source": nearest_source,
            "nearest_dhash_path": nearest_path,
            "leakage_status": status,
            "leakage_eligible": int(status == "eligible"),
        })
        if item["error"]:
            notes = row.get("notes", "")
            row["notes"] = f"{notes}; 审计错误: {item['error']}".strip("; ")
        output_rows.append(row)

    connection.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for field in AUDIT_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(input_path),
        "index": str(index_path),
        "output": str(output_path),
        "near_threshold": near_threshold,
        "rows": len(output_rows),
        "status_counts": dict(sorted(status_counts.items())),
        "eligible": status_counts["eligible"],
    }
    output_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--near-threshold", type=int, default=4)
    args = parser.parse_args()
    summary = audit_candidates(args.input, args.index, args.output, args.near_threshold)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
