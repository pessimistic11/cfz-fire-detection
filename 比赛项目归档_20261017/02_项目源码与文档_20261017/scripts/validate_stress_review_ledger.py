"""Validate the human-reviewed stress sample ledger before it can enter dev.

本工具只读 CSV / JSON 元数据，**不**读取或复制任何图像。它对每一条审核
完成样本执行以下门禁（参考
docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md §4）：

1. 字段完整性、主键唯一、SHA256 唯一；
2. 标签语义与 taxonomy 对齐，且与 stratum 不矛盾；
3. 两名独立复核人齐备、不可同一人、双人标签必须一致才能进评估；
4. `不确定` / `排除` / 无共识样本**不可**进入评估；
5. 同一 family_id+event_id 不可被分配到多个 split；
6. 拟进入 dev 的样本不可带 lockbox 路径痕迹；
7. 已知禁用来源或缺失 source_id/family_id/event_id 的样本**不可**放行；
8. CSV 必须为可读 UTF-8。

设计目标：
- 不可静默放行：任一门禁失败都输出非零退出码 + 逐行可读错误；
- JSON 摘要写 stdout、不写真实数据目录；
- 与现有 `scripts/validate_stress_review_queue.py`（审核队列）解耦，仅在
  审核完成后才被调用。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# 字段定义（任务书第 4 节最小字段；与 taxonomy §5.3 / §4.3 对齐）
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = (
    "sample_id",
    "candidate_path",
    "sha256",
    "source_id",
    "family_id",
    "event_id",
    "proposed_split",
    "stratum",
    "proposed_label",
    "reviewer_1",
    "reviewer_1_label",
    "reviewer_2",
    "reviewer_2_label",
    "consensus_label",
    "consensus_reason",
    "review_status",
    "exclusion_reason",
)

# 与 taxonomy §3 + §4 对齐：
# - 正样本：`positive/*`
# - 无火负样本：`negative/clear_background` / `negative/smoke_no_flame/*`
# - 火焰外观干扰：`negative/no_fire_like_fire/*`
# - 遮挡/不确定：单独保留为 `uncertain`，**不可**进入评估
POSITIVE_STRATA = {
    "positive/visible_flame_now/clear_flame",
    "positive/visible_flame_now/small_far_fire",
    "positive/visible_flame_now/backlit_or_occluded/backlit_smoke",
    "positive/visible_flame_now/backlit_or_occluded/occluded_object",
    "positive/smoke_drives_fire/smoke_with_flame",
}
NEGATIVE_STRATA = {
    "negative/clear_background",
    "negative/smoke_no_flame/distant_thin_smoke",
    "negative/smoke_no_flame/backlit_smoke_cloud",
    "negative/smoke_no_flame/steam_or_vapor",
    "negative/no_fire_like_fire/sunset_or_dawn_glow",
    "negative/no_fire_like_fire/bright_light_glare",
    "negative/no_fire_like_fire/reflective_surface",
    "negative/no_fire_like_fire/warm_color_object",
}
UNCERTAIN_STRATA = {
    "uncertain/occlusion_or_ambiguous",
}
EXCLUDED_STRATA = {
    "excluded/duplicate",
    "excluded/near_duplicate",
    "excluded/label_conflict",
    "excluded/source_not_approved",
}
ALL_STRATA = POSITIVE_STRATA | NEGATIVE_STRATA | UNCERTAIN_STRATA | EXCLUDED_STRATA

ALLOWED_LABELS = {"0", "1"}
ALLOWED_REVIEW_STATUS = {"accepted", "rejected", "uncertain"}
ALLOWED_SPLITS = {"dev", "lockbox", "stress_dev_v1"}

# 已知禁用来源（来自 configs/DATA_SOURCE_REGISTRY.yaml + CLAUDE.md §0）。
# 该集合只是审计用防呆，不替代注册表的真正门禁（build_blind_val_v2.py
# 会通过 exclusion index 强制）。
BANNED_SOURCE_IDS = {
    "official_competition_train",
    "dfire_archive",
    "blind_val_v1",
    "blind_val_v1_dev",
    "blind_val_v1_lockbox",
    "blind_val_v1_stress_dev_v1",
    "q1_train_manifest",  # qwen_pilot_100_seed20260715 已用于训练
}

# lockbox 路径痕迹：一旦 sample.candidate_path 出现 lockbox 路径前缀，
# 即便 proposed_split=dev，也必须拒绝（任务书第 5 节第 6 条）。
LOCKBOX_PATH_HINTS = (
    "blind_val_v1_lockbox",
    "blind_val_v2_lockbox",
    "/private/",
    "/lockbox/",
)

# 控制字段长度，避免审计日志被超长字符串污染。
MAX_FIELD_LEN = {
    "sample_id": 128,
    "candidate_path": 1024,
    "sha256": 64,
    "source_id": 128,
    "family_id": 128,
    "event_id": 128,
    "proposed_split": 16,
    "stratum": 96,
    "proposed_label": 4,
    "reviewer_1": 128,
    "reviewer_1_label": 4,
    "reviewer_2": 128,
    "reviewer_2_label": 4,
    "consensus_label": 4,
    "consensus_reason": 2048,
    "review_status": 16,
    "exclusion_reason": 2048,
}


# ---------------------------------------------------------------------------
# 编码 / 解析
# ---------------------------------------------------------------------------


class LedgerFormatError(Exception):
    """CSV 文件无法按 UTF-8 读取时抛出。"""


def _open_ledger(path: Path) -> list[dict[str, str]]:
    """读取 ledger CSV；编码不可读时立刻抛出 LedgerFormatError。"""
    try:
        # 先 raw 读一遍做 BOM 与编码嗅探：
        raw = path.read_bytes()
    except OSError as exc:
        raise LedgerFormatError(f"cannot read ledger file: {exc}") from exc
    if raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LedgerFormatError(
                f"ledger must be UTF-8 decodable, got {exc}"
            ) from exc
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        return []
    seen = set()
    missing = []
    for field in REQUIRED_FIELDS:
        if field not in reader.fieldnames:
            missing.append(field)
        seen.add(field)
    if missing:
        raise LedgerFormatError(
            f"ledger missing required fields: {', '.join(missing)}"
        )
    return [dict(row) for row in reader]


def _sha256_format(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F]{64}", value or ""))


# ---------------------------------------------------------------------------
# 主校验
# ---------------------------------------------------------------------------


def validate_ledger(
    rows: Iterable[dict[str, str]],
    *,
    banned_source_ids: set[str] | None = None,
    lockbox_path_hints: tuple[str, ...] | None = None,
) -> dict:
    """对每行做门禁；返回结构化报告。"""
    banned_source_ids = (
        set(banned_source_ids) if banned_source_ids is not None else set(BANNED_SOURCE_IDS)
    )
    lockbox_path_hints = lockbox_path_hints or LOCKBOX_PATH_HINTS

    errors: list[str] = []
    warnings: list[str] = []

    seen_sample_id: set[str] = set()
    seen_sha256: set[str] = set()
    # family+event → set of splits
    family_event_to_splits: dict[tuple[str, str], set[str]] = {}

    stratum_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    review_status_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    consensus_agree = 0
    consensus_disagree = 0

    accepted_rows = 0
    blocking_errors = 0

    for index, row in enumerate(rows, start=2):
        # 字段类型归一化：所有字段以 strip 后的字符串对待，空串视作缺失。
        norm = {f: (row.get(f, "") or "").strip() for f in REQUIRED_FIELDS}

        # ---- 1. 字段完整性 ----
        empty_required = [
            f for f in REQUIRED_FIELDS if not norm[f]
        ]
        # exclusion_reason 允许为空（accepted 时不要求）
        if norm["review_status"] != "rejected":
            empty_required = [f for f in empty_required if f != "exclusion_reason"]

        # R6：uncertain / excluded 行的 reviewer/reviewer_*_label/consensus_label/proposed_label 允许为空
        # （任务书 R6 推荐方案：标签字段允许空，但 reason 必填）
        if norm.get("stratum", "") in UNCERTAIN_STRATA | EXCLUDED_STRATA:
            for f in (
                "proposed_label",
                "reviewer_1", "reviewer_2",
                "reviewer_1_label", "reviewer_2_label",
                "consensus_label",
            ):
                empty_required = [x for x in empty_required if x != f]
            # uncertain/excluded 行必须 review_status=rejected 且 exclusion_reason/consensus_reason 非空
            if norm["review_status"] != "rejected":
                errors.append(
                    f"row {index}: {norm['stratum']!r} stratum must be "
                    f"review_status=rejected; got {norm['review_status']!r}"
                )
                blocking_errors += 1
                continue
            if not norm["exclusion_reason"]:
                errors.append(f"row {index}: exclusion_reason is empty")
                blocking_errors += 1
                continue
            if not norm["consensus_reason"]:
                errors.append(f"row {index}: consensus_reason is empty")
                blocking_errors += 1
                continue
        if empty_required:
            errors.append(
                f"row {index}: missing required fields: {', '.join(empty_required)}"
            )
            blocking_errors += 1
            continue

        # 字段长度护栏
        overlong = [
            f for f, limit in MAX_FIELD_LEN.items()
            if len(norm[f]) > limit
        ]
        if overlong:
            errors.append(
                f"row {index}: field(s) exceed max length: {', '.join(overlong)}"
            )
            blocking_errors += 1
            continue

        # ---- 2. 主键唯一 + SHA256 唯一 ----
        if norm["sample_id"] in seen_sample_id:
            errors.append(
                f"row {index}: duplicate sample_id={norm['sample_id']}"
            )
            blocking_errors += 1
            continue
        seen_sample_id.add(norm["sample_id"])

        if not _sha256_format(norm["sha256"]):
            errors.append(
                f"row {index}: sha256 must be 64 hex chars, got {norm['sha256'][:12]}..."
            )
            blocking_errors += 1
            continue
        if norm["sha256"] in seen_sha256:
            errors.append(
                f"row {index}: duplicate sha256={norm['sha256']}"
            )
            blocking_errors += 1
            continue
        seen_sha256.add(norm["sha256"])

        # ---- 3. 标签 / 状态 / split 字段语义 ----
        if norm["proposed_split"] not in ALLOWED_SPLITS:
            errors.append(
                f"row {index}: invalid proposed_split={norm['proposed_split']!r}; "
                f"allowed={sorted(ALLOWED_SPLITS)}"
            )
            blocking_errors += 1
            continue
        split_counts[norm["proposed_split"]] += 1

        if norm["review_status"] not in ALLOWED_REVIEW_STATUS:
            errors.append(
                f"row {index}: invalid review_status={norm['review_status']!r}; "
                f"allowed={sorted(ALLOWED_REVIEW_STATUS)}"
            )
            blocking_errors += 1
            continue
        review_status_counts[norm["review_status"]] += 1

        if norm["stratum"] not in ALL_STRATA:
            errors.append(
                f"row {index}: invalid stratum={norm['stratum']!r}; "
                f"allowed values defined by taxonomy §3"
            )
            blocking_errors += 1
            continue
        stratum_counts[norm["stratum"]] += 1

        # proposed_label：对 POSITIVE/NEGATIVE 行必须 0/1；
        # 对 uncertain/excluded 行允许空（任务书 R6 推荐方案），由后续专属分支校验。
        if norm["stratum"] in UNCERTAIN_STRATA | EXCLUDED_STRATA:
            allowed_label = ALLOWED_LABELS | {""}
        else:
            allowed_label = ALLOWED_LABELS
        if norm["proposed_label"] not in allowed_label:
            errors.append(
                f"row {index}: invalid proposed_label={norm['proposed_label']!r}; "
                f"allowed=0/1 (uncertain/excluded 允许空)"
            )
            blocking_errors += 1
            continue
        if norm["proposed_label"] in ALLOWED_LABELS:
            label_counts[norm["proposed_label"]] += 1

        # 0a. R6 修复：uncertain / excluded 行的语义——
        #     - `proposed_label` / 双审标签 / `consensus_label` 允许为空（任务书 R6 推荐方案）；
        #     - 必须 `review_status=rejected`；
        #     - `exclusion_reason` 与 `consensus_reason` 必填（写明拒绝理由）。
        #     这样后续不确定/排除门禁才能精准报错，避免标签被强行赋值的语义矛盾。
        if norm["stratum"] in UNCERTAIN_STRATA | EXCLUDED_STRATA:
            if norm["review_status"] != "rejected":
                errors.append(
                    f"row {index}: {norm['stratum']!r} stratum must be "
                    f"review_status=rejected; got {norm['review_status']!r}"
                )
                blocking_errors += 1
                continue
            # consensus_reason 与 exclusion_reason 必填；reviewer_*_label/consensus_label 允许空
            if not norm["consensus_reason"]:
                errors.append(
                    f"row {index}: consensus_reason is empty; reviewers must record rationale"
                )
                blocking_errors += 1
                continue
            if not norm["exclusion_reason"]:
                errors.append(
                    f"row {index}: exclusion_reason is empty for "
                    f"{norm['stratum']!r} stratum (review_status=rejected)"
                )
                blocking_errors += 1
                continue
            # 仅记入计数后跳过该行剩余门禁；accepted_rows 不增加
            continue

        # 正/负标签与 stratum 一致性（仅对 POSITIVE/NEGATIVE 行适用）
        if norm["proposed_label"] == "1" and norm["stratum"] not in POSITIVE_STRATA:
            errors.append(
                f"row {index}: positive label conflicts with stratum {norm['stratum']}"
            )
            blocking_errors += 1
            continue
        if norm["proposed_label"] == "0" and norm["stratum"] not in NEGATIVE_STRATA:
            errors.append(
                f"row {index}: negative label conflicts with stratum {norm['stratum']}"
            )
            blocking_errors += 1
            continue

        # ---- 4. 双人审核 ----
        if not norm["reviewer_1"] or not norm["reviewer_2"]:
            errors.append(
                f"row {index}: requires two distinct reviewers (reviewer_1/reviewer_2)"
            )
            blocking_errors += 1
            continue
        if norm["reviewer_1"] == norm["reviewer_2"]:
            errors.append(
                f"row {index}: reviewer_1 == reviewer_2 ({norm['reviewer_1']!r})"
            )
            blocking_errors += 1
            continue
        if norm["reviewer_1_label"] not in ALLOWED_LABELS:
            errors.append(
                f"row {index}: reviewer_1_label must be 0/1, got {norm['reviewer_1_label']!r}"
            )
            blocking_errors += 1
            continue
        if norm["reviewer_2_label"] not in ALLOWED_LABELS:
            errors.append(
                f"row {index}: reviewer_2_label must be 0/1, got {norm['reviewer_2_label']!r}"
            )
            blocking_errors += 1
            continue

        if norm["reviewer_1_label"] != norm["reviewer_2_label"]:
            consensus_disagree += 1
            if norm["review_status"] == "accepted":
                errors.append(
                    f"row {index}: reviewer_1_label != reviewer_2_label "
                    f"({norm['reviewer_1_label']!r} vs {norm['reviewer_2_label']!r}) "
                    "but review_status=accepted"
                )
                blocking_errors += 1
                continue
        else:
            consensus_agree += 1

        # consensus_label 必须等于 (reviewer_1_label == reviewer_2_label) 的值
        if norm["consensus_label"] != norm["reviewer_1_label"]:
            errors.append(
                f"row {index}: consensus_label={norm['consensus_label']!r} "
                f"must match reviewer agreement ({norm['reviewer_1_label']!r})"
            )
            blocking_errors += 1
            continue
        # consensus_reason 不能为空（即使 accepted 也要写明判据）
        if not norm["consensus_reason"]:
            errors.append(
                f"row {index}: consensus_reason is empty; reviewers must record rationale"
            )
            blocking_errors += 1
            continue

        # ---- 5. 不可进入评估的状态（uncertain/excluded 已在前置门禁覆盖） ----
        if norm["review_status"] == "uncertain":
            errors.append(
                f"row {index}: review_status=uncertain cannot enter evaluation"
            )
            blocking_errors += 1
            continue

        # ---- 6. family / event 切分纪律 ----
        # 同一 family+event 不可跨多个 split
        key = (norm["family_id"], norm["event_id"])
        family_event_to_splits.setdefault(key, set()).add(norm["proposed_split"])

        # ---- 7. 来源 / 路径防呆 ----
        if norm["source_id"] in banned_source_ids:
            errors.append(
                f"row {index}: banned source_id={norm['source_id']!r}"
            )
            blocking_errors += 1
            continue
        # 三段 ID 必须齐全；前面 missing 检查已覆盖，但语义层再加一道
        for f in ("source_id", "family_id", "event_id"):
            if norm[f].lower() in {"", "n/a", "none", "unknown"}:
                errors.append(
                    f"row {index}: {f} must be a real identifier, got {norm[f]!r}"
                )
                blocking_errors += 1
                break
        else:
            # ---- 8. lockbox 路径痕迹检查（仅 dev 行） ----
            if norm["proposed_split"] == "dev":
                lowered = norm["candidate_path"].lower()
                hit = next((h for h in lockbox_path_hints if h.lower() in lowered), None)
                if hit is not None:
                    errors.append(
                        f"row {index}: dev sample carries lockbox path hint {hit!r} "
                        f"in candidate_path={norm['candidate_path']!r}"
                    )
                    blocking_errors += 1
                    continue

            # 一切通过；累计 accepted
            accepted_rows += 1

    # ---- 9. 全表级门禁：family+event 跨 split 校验 ----
    for (fid, eid), splits in sorted(family_event_to_splits.items()):
        if len(splits) > 1:
            errors.append(
                f"family_id={fid} event_id={eid} appears in multiple splits: "
                f"{sorted(splits)}"
            )
            blocking_errors += 1

    blocking = blocking_errors > 0
    accepted_rows_count = accepted_rows

    return {
        "valid": not blocking,
        "blocking_errors": blocking_errors,
        "warnings": len(warnings),
        "accepted_rows": accepted_rows,
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "review_status_counts": dict(sorted(review_status_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "consensus_agree": consensus_agree,
        "consensus_disagree": consensus_disagree,
        "double_review_rate": (
            consensus_agree / (consensus_agree + consensus_disagree)
            if (consensus_agree + consensus_disagree) else 0.0
        ),
        "errors": errors,
        "warnings_list": warnings,
        # 仅用于一次性报告消费方，**不**写真实数据目录
        "reviewable_for_dev_or_lockbox": accepted_rows_count,
    }


def validate_ledger_file(
    path: Path,
    *,
    banned_source_ids: set[str] | None = None,
    lockbox_path_hints: tuple[str, ...] | None = None,
) -> dict:
    """读 CSV 文件并返回 validate_ledger 的报告；编码错误抛出。"""
    rows = _open_ledger(path)
    report = validate_ledger(
        rows,
        banned_source_ids=banned_source_ids,
        lockbox_path_hints=lockbox_path_hints,
    )
    report["rows"] = len(rows)
    report["ledger_path"] = str(path)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        required=True,
        help="审核台账 CSV（UTF-8）",
    )
    parser.add_argument(
        "--banned-source-id",
        action="append",
        default=[],
        help=(
            "追加禁用 source_id（可多次），与内置默认禁用集求并集。"
            "内置默认永远生效，无法通过此参数移除。"
        ),
    )
    args = parser.parse_args(argv)

    # R5 修复：内置默认禁用源不可被空集合替换；CLI 永远是默认 ∪ 用户追加。
    effective_banned = BANNED_SOURCE_IDS | set(args.banned_source_id)

    try:
        report = validate_ledger_file(
            args.ledger,
            banned_source_ids=effective_banned,
        )
    except LedgerFormatError as exc:
        sys.stderr.write(f"LEDGER_FORMAT_ERROR: {exc}\n")
        return 2

    # JSON 摘要只走 stdout；不写入任何数据目录
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if not report["valid"]:
        sys.stderr.write(
            f"BLOCKED: {report['blocking_errors']} blocking error(s); see JSON.\n"
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
