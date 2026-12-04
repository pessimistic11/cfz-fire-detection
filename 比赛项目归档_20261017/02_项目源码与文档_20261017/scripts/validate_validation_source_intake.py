#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证候选来源预检 CLI（来源级准入门禁）

本工具只做"来源级预检"：检查候选样本 CSV 中每一行的元数据是否齐全、合规、可追溯。
它**不**读取图片、**不**复制图片、**不**下载数据、**不**构建 dev/lockbox。

通过该工具 ≠ 准 dev/lockbox。该工具仅证明该条目可被打包到"人工审核候选包"。
任何进入 dev/lockbox 的决策必须由人工双审 + 后续正式评审流程确认。

退出码：
  0 = 全部通过（passed_rows == total_rows 且无 block_reasons）
  1 = 任一行命中拒绝条件（阻断）
  2 = CLI/IO 错误（CSV 缺失、字段缺失等）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_VERSION = "validate_validation_source_intake/v1.0.0"

# 强制 stdout 为 UTF-8，避免 Windows cp936 把中文转义成 GBK 字节。
# CI / pytest 子进程 capture 默认用 bytes，因此即便主机是 cp936，
# 我们直接写 UTF-8 字节流到 buffer.buffer。
if hasattr(sys.stdout, "buffer"):
    _UTF8_STDOUT = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
else:
    _UTF8_STDOUT = sys.stdout

# 默认禁用源（不可被 CLI 清空，CLI --extra-blocked-source 只能追加）
DEFAULT_BLOCKED_SOURCES = frozenset({
    "dfire_archive",
    "official_competition_train",
    "blind_val_v1",
})

# 必需字段（按任务书 §3 顺序）
REQUIRED_FIELDS = (
    "sample_id",
    "sha256",
    "candidate_path",
    "source_id",
    "source_url",
    "license_status",
    "license_evidence_url",
    "permitted_internal_evaluation",
    "family_id",
    "event_id",
    "collection_date",
    "proposed_use",
    "review_package_status",
    "exclusion_status",
    "notes",
)

# 三个 ID 字段不允许 missing / unknown / n-a
ID_FIELDS = ("source_id", "family_id", "event_id")
ID_FORBIDDEN_TOKENS = {"unknown", "n-a", "n_a", "na", "none", "null", ""}


def _is_blank(v: Any) -> bool:
    if v is None:
        return True
    s = str(v).strip().lower()
    return s in ("", "unknown", "n-a", "n_a", "na", "none", "null")


def _is_truthy(v: Any) -> bool:
    return str(v).strip().lower() == "true"


def _normalize(v: Any) -> str:
    return "" if v is None else str(v).strip()


# F3 修复：URL 校验 — 必须是非空 http:// 或 https:// URL。
_HTTP_URL_RE = re.compile(r"^https?://[^\s]+$", re.IGNORECASE)


def _is_http_url(v: Any) -> bool:
    """F3: 必须是非空 http:// 或 https:// URL；空、空白、纯文本均拒绝。"""
    s = _normalize(v)
    if not s:
        return False
    return bool(_HTTP_URL_RE.match(s))


# F3 修复：SHA256 格式校验 — 必须为 64 位十六进制字符（大小写均可）。
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_sha256_format(v: Any) -> bool:
    """F3: 必须为 64 位十六进制字符。"""
    s = _normalize(v)
    if not s:
        return False
    return bool(_SHA256_RE.match(s))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="validate_validation_source_intake",
        description=(
            "验证候选来源清单（CSV）的来源级预检。仅允许条目进入人工审核候选包，"
            "不等同于准入 dev/lockbox。"
        ),
    )
    p.add_argument("--csv", required=True, help="输入 CSV 路径（必需字段见 REQUIRED_FIELDS）")
    p.add_argument(
        "--output",
        default=None,
        help="JSON 摘要输出路径（默认 stdout）",
    )
    p.add_argument(
        "--extra-blocked-source",
        action="append",
        default=[],
        dest="extra_blocked_sources",
        help="追加额外禁用源（可重复）。**只能追加**，不能删除默认禁用源。",
    )
    return p.parse_args(argv)


def _load_csv(csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    if not csv_path.exists():
        return [], [f"CSV_NOT_FOUND: {csv_path}"]
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return [], ["CSV_EMPTY_OR_HEADER_MISSING"]
        # 检查必需字段（顺序不限，但要存在）
        missing = [fld for fld in REQUIRED_FIELDS if fld not in reader.fieldnames]
        if missing:
            return [], [f"CSV_MISSING_FIELDS: {','.join(missing)}"]
        for raw_idx, raw_row in enumerate(reader, start=2):  # 行号从 2 开始（含 header）
            rows.append({k: ("" if v is None else str(v)) for k, v in raw_row.items()})
    return rows, errors


def evaluate_rows(
    rows: list[dict[str, str]],
    extra_blocked_sources: list[str] | None = None,
) -> dict:
    """
    评估每行 CSV 数据；返回包含 block_reasons 等信息的 dict。
    绝不修改 rows。
    """
    extra = set()
    if extra_blocked_sources:
        extra = {s.strip() for s in extra_blocked_sources if s and s.strip()}

    # 默认禁用源始终生效（不可被 CLI 清空）
    effective_blocked = set(DEFAULT_BLOCKED_SOURCES) | extra

    block_reasons: list[dict[str, str]] = []
    blocked_sources_seen: set[str] = set()

    # 用于重复 / 归属矛盾检测
    sha_index: dict[str, list[int]] = defaultdict(list)
    sample_index: dict[str, list[dict]] = defaultdict(list)
    family_event_per_sample: dict[str, set[tuple[str, str]]] = defaultdict(set)

    passed = 0
    blocked = 0

    def _row_blocked(idx_in_block: int) -> bool:
        """检查同一行最近一次记录的 block_reasons 是否属于 idx 行。"""
        return bool(block_reasons) and block_reasons[-1]["row"] == f"row#{idx_in_block + 2}"

    for idx, row in enumerate(rows):
        sample_id = _normalize(row.get("sample_id"))
        row_label = f"row#{idx + 2}"  # +2 = 数据行号（含 header）

        def add(reason_code: str, detail: str = "") -> None:
            block_reasons.append({
                "row": row_label,
                "sample_id": sample_id,
                "reason": reason_code,
                "detail": detail,
            })

        # 空行：跳过（不计入 total），但如果整行为空不报错
        all_blank = all(_is_blank(row.get(f)) for f in REQUIRED_FIELDS)
        if all_blank:
            continue

        # 收集重复 / 归属（仅对格式合法的 SHA256 入索引，避免误报 DUPLICATE）
        sha = _normalize(row.get("sha256")).lower()
        if sha and _is_sha256_format(sha):
            sha_index[sha].append(idx + 2)
        if sample_id:
            sample_index[sample_id].append({"row": idx + 2, "row_obj": row})
            family_event_per_sample[sample_id].add(
                (_normalize(row.get("family_id")), _normalize(row.get("event_id")))
            )

        # 规则 1：source_id 命中默认/追加禁用源
        source_id = _normalize(row.get("source_id"))
        if source_id in effective_blocked:
            blocked_sources_seen.add(source_id)
            add(
                "BLOCKED_SOURCE",
                f"source_id={source_id!r} 在禁用源清单中（默认={sorted(DEFAULT_BLOCKED_SOURCES)} + 追加={sorted(extra)}）",
            )
            blocked += 1
            continue

        # 规则 2：source/family/event 缺失或为 unknown/n-a
        for fld in ID_FIELDS:
            v = _normalize(row.get(fld))
            if _is_blank(v) or v.lower() in ID_FORBIDDEN_TOKENS:
                add("MISSING_OR_UNKNOWN_ID", f"{fld}={v!r} 缺失或为 unknown/n-a")

        # 规则 3：license_status != confirmed 或 permitted_internal_evaluation != true
        ls = _normalize(row.get("license_status")).lower()
        if ls != "confirmed":
            add("LICENSE_NOT_CONFIRMED", f"license_status={ls!r}（要求 'confirmed'）")
        pie = row.get("permitted_internal_evaluation")
        if not _is_truthy(pie):
            add("INTERNAL_EVAL_NOT_PERMITTED", f"permitted_internal_evaluation={pie!r}（要求 'true'）")

        # 规则 4a：license_evidence_url 必须是非空 http(s) URL
        ev_raw = row.get("license_evidence_url")
        if not ev_raw or not _is_http_url(ev_raw):
            add(
                "LICENSE_EVIDENCE_URL_INVALID",
                f"license_evidence_url={ev_raw!r} 缺失或不是 http(s)://... 形式",
            )

        # F3 规则 4b：source_url 必须是非空 http(s) URL
        su_raw = row.get("source_url")
        if not su_raw or not _is_http_url(su_raw):
            add(
                "SOURCE_URL_INVALID",
                f"source_url={su_raw!r} 缺失或不是 http(s)://... 形式",
            )

        # 规则 5：proposed_use 不是 stress_dev_candidate
        pu = _normalize(row.get("proposed_use")).lower()
        if pu != "stress_dev_candidate":
            add("PROPOSED_USE_NOT_STRESS_DEV_CANDIDATE", f"proposed_use={pu!r}（要求 'stress_dev_candidate'）")

        # 规则 6：review_package_status 不是 not_yet_reviewed
        rps = _normalize(row.get("review_package_status")).lower()
        if rps != "not_yet_reviewed":
            add("REVIEW_PACKAGE_STATUS_NOT_PENDING", f"review_package_status={rps!r}（要求 'not_yet_reviewed'）")

        # 规则 8：exclusion_status 不是 clear
        es = _normalize(row.get("exclusion_status")).lower()
        if es != "clear":
            add("EXCLUSION_STATUS_NOT_CLEAR", f"exclusion_status={es!r}（要求 'clear'）")

        # F3 修复：SHA256 必须为 64 位十六进制字符；缺失和格式非法分别给出可读阻断原因
        sha = _normalize(row.get("sha256")).lower()
        if not sha:
            add("SHA256_MISSING", "sha256 缺失或为空")
        elif not _is_sha256_format(sha):
            add(
                "SHA256_INVALID_FORMAT",
                f"sha256={_normalize(row.get('sha256'))!r} 不是 64 位十六进制字符",
            )

        # sample_id 缺失
        if not sample_id:
            add("SAMPLE_ID_MISSING", "sample_id 缺失或为空")

        # collection_date 缺失（最小要求）
        if _is_blank(row.get("collection_date")):
            add("COLLECTION_DATE_MISSING", "collection_date 缺失或为空")

        # candidate_path 缺失
        if _is_blank(row.get("candidate_path")):
            add("CANDIDATE_PATH_MISSING", "candidate_path 缺失或为空")

        # 收集本次"属于本行"的 block_reasons
        my_reasons = [r for r in block_reasons if r["row"] == row_label]
        if my_reasons:
            blocked += 1
        else:
            passed += 1

    # 规则 7：SHA 重复 / sample_id 重复 / 跨行 family/event 矛盾（一次性汇总）
    # 注：每行的 passed/blocked 计数已在前面阶段准确记录；这里仅追加 block_reasons 条目。
    for sha, rows_list in sha_index.items():
        if len(rows_list) > 1:
            for ln in rows_list:
                block_reasons.append({
                    "row": f"row#{ln}",
                    "sample_id": _normalize(rows[ln - 2].get("sample_id")),
                    "reason": "DUPLICATE_SHA256",
                    "detail": f"sha256={sha!r} 在 {len(rows_list)} 行重复",
                })

    for sid, occurrences in sample_index.items():
        if len(occurrences) > 1:
            for occ in occurrences:
                block_reasons.append({
                    "row": f"row#{occ['row']}",
                    "sample_id": sid,
                    "reason": "DUPLICATE_SAMPLE_ID",
                    "detail": f"sample_id={sid!r} 在 {len(occurrences)} 行重复",
                })

    for sid, fes in family_event_per_sample.items():
        if len(fes) > 1:
            for row_idx in [o["row"] for o in sample_index[sid]]:
                block_reasons.append({
                    "row": f"row#{row_idx}",
                    "sample_id": sid,
                    "reason": "SAMPLE_FAMILY_EVENT_MISMATCH",
                    "detail": f"sample_id={sid!r} 跨多行 family/event 归属矛盾: {sorted(fes)}",
                })

    # 因 dup/矛盾是跨行规则，会影响之前按"每行单算"统计的 passed/blocked。
    # 修正策略：对任何在 block_reasons 中出现过的行，强制计入 blocked。
    rows_with_any_block: set[str] = set()
    for r in block_reasons:
        rows_with_any_block.add(r["row"])

    passed = 0
    blocked = 0
    for idx, row in enumerate(rows):
        # 空行：跳过（不计入 total，也不计入 passed/blocked）
        if all(_is_blank(row.get(f)) for f in REQUIRED_FIELDS):
            continue
        row_label = f"row#{idx + 2}"
        if row_label in rows_with_any_block:
            blocked += 1
        else:
            passed += 1

    summary = {
        "tool_version": TOOL_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_rows": len(rows),
        "passed_rows": passed,
        "blocked_rows": blocked,
        "block_reasons": block_reasons,
        "blocked_sources_seen": sorted(blocked_sources_seen),
        "default_blocked_sources": sorted(DEFAULT_BLOCKED_SOURCES),
        "extra_blocked_sources_cli": sorted(extra),
        "effective_blocked_sources": sorted(effective_blocked),
        "disclaimer": (
            "本工具只允许条目进入人工审核候选包；"
            "通过 ≠ 准 dev/lockbox，必须经过人工双审与正式评审流程。"
        ),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    csv_path = Path(args.csv)
    rows, load_errors = _load_csv(csv_path)
    if load_errors:
        summary = {
            "tool_version": TOOL_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_rows": 0,
            "passed_rows": 0,
            "blocked_rows": 0,
            "block_reasons": [{"row": "n/a", "sample_id": "", "reason": code, "detail": ""} for code in load_errors],
            "blocked_sources_seen": [],
            "default_blocked_sources": sorted(DEFAULT_BLOCKED_SOURCES),
            "extra_blocked_sources_cli": sorted(set(args.extra_blocked_sources)),
            "effective_blocked_sources": sorted(DEFAULT_BLOCKED_SOURCES | set(args.extra_blocked_sources)),
            "disclaimer": "CSV 加载失败，工具退出码 = 2。",
        }
        text = json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            _UTF8_STDOUT.write(text + "\n")
            _UTF8_STDOUT.flush()
        return 2

    summary = evaluate_rows(rows, args.extra_blocked_sources)
    text = json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        _UTF8_STDOUT.write(text + "\n")
        _UTF8_STDOUT.flush()

    return 0 if (summary["blocked_rows"] == 0 and not summary["block_reasons"]) else 1


if __name__ == "__main__":
    sys.exit(main())