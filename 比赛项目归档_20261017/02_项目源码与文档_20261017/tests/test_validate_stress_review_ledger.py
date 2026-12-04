"""Tests for stress-review human-review ledger validator.

覆盖 stress-review ledger 的字段、共识、分组与路径门禁。
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, ".")

from scripts.validate_stress_review_ledger import (
    REQUIRED_FIELDS,
    LedgerFormatError,
    validate_ledger,
    validate_ledger_file,
)


# ---------------------------------------------------------------------------
# 最小合格行（positive/visible_flame_now/clear_flame）
# ---------------------------------------------------------------------------


def _minimal_accepted_row(**overrides):
    row = {
        "sample_id": "pos_001",
        "candidate_path": "F:/AI/fire_project/datasets/external/dfire_only_fire_0001.jpg",
        "sha256": "0" * 64,
        "source_id": "boreal_forest_fire_subset_b",
        "family_id": "boreal_backlit_smoke_2025",
        "event_id": "event_2025_07_15_A",
        "proposed_split": "dev",
        "stratum": "positive/visible_flame_now/clear_flame",
        "proposed_label": "1",
        "reviewer_1": "alice",
        "reviewer_1_label": "1",
        "reviewer_2": "bob",
        "reviewer_2_label": "1",
        "consensus_label": "1",
        "consensus_reason": "肉眼可见火焰像素簇，与上下文一致。",
        "review_status": "accepted",
        "exclusion_reason": "",
    }
    row.update(overrides)
    return row


def _minimal_accepted_negative(**overrides):
    return _minimal_accepted_row(
        sample_id="neg_001",
        sha256="1" * 64,
        candidate_path="F:/AI/fire_project/datasets/external/dfire_only_smoke_0044.jpg",
        source_id="pixabay_vapor_set",
        family_id="pixabay_vapor_distant_2025",
        event_id="event_pv_2025_07_A",
        stratum="negative/smoke_no_flame/distant_thin_smoke",
        proposed_label="0",
        reviewer_1_label="0",
        reviewer_2_label="0",
        consensus_label="0",
        consensus_reason="远距离淡薄烟，与 Q1 epoch2 FN 0044 视觉等价。",
    )


# ---------------------------------------------------------------------------
# 1. 完全合格的最小台账
# ---------------------------------------------------------------------------


def test_minimal_ledger_is_valid(tmp_path: Path):
    rows = [
        _minimal_accepted_row(),
        _minimal_accepted_negative(),
    ]
    report = validate_ledger(rows)
    assert report["valid"] is True
    assert report["blocking_errors"] == 0
    assert report["accepted_rows"] == 2
    assert report["stratum_counts"] == {
        "negative/smoke_no_flame/distant_thin_smoke": 1,
        "positive/visible_flame_now/clear_flame": 1,
    }
    assert report["label_counts"] == {"0": 1, "1": 1}
    assert report["consensus_agree"] == 2
    assert report["consensus_disagree"] == 0
    assert report["double_review_rate"] == 1.0


def test_minimal_ledger_via_file(tmp_path: Path):
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text(
        ",".join(REQUIRED_FIELDS) + "\n"
        + ",".join(
            [
                "pos_001",
                "F:/datasets/ext/a.jpg",
                "0" * 64,
                "boreal_forest_fire_subset_b",
                "boreal_backlit_smoke_2025",
                "event_2025_07_15_A",
                "dev",
                "positive/visible_flame_now/clear_flame",
                "1",
                "alice",
                "1",
                "bob",
                "1",
                "1",
                "可见火焰像素簇。",
                "accepted",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = validate_ledger_file(csv_path)
    assert report["valid"] is True
    assert report["rows"] == 1
    assert report["accepted_rows"] == 1


# ---------------------------------------------------------------------------
# 2. 每个门禁至少一个失败样例
# ---------------------------------------------------------------------------


def test_missing_field_blocks(tmp_path: Path):
    bad = _minimal_accepted_row()
    del bad["sha256"]
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("missing required fields" in e for e in report["errors"])
    assert any("sha256" in e for e in report["errors"])


def test_duplicate_sample_id_blocks():
    a = _minimal_accepted_row()
    b = _minimal_accepted_row(sha256="2" * 64, sample_id=a["sample_id"])
    report = validate_ledger([a, b])
    assert report["valid"] is False
    assert any("duplicate sample_id" in e for e in report["errors"])


def test_duplicate_sha256_blocks():
    a = _minimal_accepted_row(sha256="a" * 64)
    b = _minimal_accepted_row(sample_id="pos_002", sha256=a["sha256"])
    report = validate_ledger([a, b])
    assert report["valid"] is False
    assert any("duplicate sha256" in e for e in report["errors"])


def test_invalid_sha256_format_blocks():
    bad = _minimal_accepted_row(sha256="not-a-hash")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("sha256 must be 64 hex chars" in e for e in report["errors"])


def test_invalid_stratum_blocks():
    bad = _minimal_accepted_row(stratum="positive/visible_flame_now/no_such_bucket")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("invalid stratum" in e for e in report["errors"])


def test_invalid_review_status_blocks():
    bad = _minimal_accepted_row(review_status="approved")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("invalid review_status" in e for e in report["errors"])


def test_invalid_proposed_split_blocks():
    bad = _minimal_accepted_row(proposed_split="validation")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("invalid proposed_split" in e for e in report["errors"])


def test_positive_label_with_negative_stratum_blocks():
    bad = _minimal_accepted_row(stratum="negative/clear_background", proposed_label="1")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("positive label conflicts" in e for e in report["errors"])


def test_negative_label_with_positive_stratum_blocks():
    bad = _minimal_accepted_row(
        stratum="positive/visible_flame_now/clear_flame",
        proposed_label="0",
        reviewer_1_label="0",
        reviewer_2_label="0",
        consensus_label="0",
    )
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("negative label conflicts" in e for e in report["errors"])


# ---------------------------------------------------------------------------
# 3. 双审规则
# ---------------------------------------------------------------------------


def test_missing_reviewer_blocks():
    """reviewer_2 为空时既报 missing fields 也无法进双审检查；任一错误都视为 block。"""
    bad = _minimal_accepted_row(reviewer_2="")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert report["blocking_errors"] >= 1
    # 必须能命中"missing required fields: ... reviewer_2"
    assert any("missing required fields" in e and "reviewer_2" in e for e in report["errors"])


def test_same_reviewer_blocks():
    bad = _minimal_accepted_row(reviewer_1="alice", reviewer_2="alice")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("reviewer_1 == reviewer_2" in e for e in report["errors"])


def test_disagree_but_marked_accepted_blocks():
    bad = _minimal_accepted_row(reviewer_1_label="1", reviewer_2_label="0", consensus_label="0")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("reviewer_1_label != reviewer_2_label" in e for e in report["errors"])


def test_consensus_label_mismatch_blocks():
    bad = _minimal_accepted_row(consensus_label="0")  # reviewers 同意 1
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("consensus_label=" in e for e in report["errors"])


def test_empty_consensus_reason_blocks():
    bad = _minimal_accepted_row(consensus_reason="")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("consensus_reason" in e for e in report["errors"])


# ---------------------------------------------------------------------------
# 4. 不确定 / 排除 / 无共识样本不能进评估
# ---------------------------------------------------------------------------


def test_uncertain_stratum_must_be_rejected():
    """uncertain stratum 即使配 negative label 也必须 review_status=rejected 才能 block 通过。

    R6 修复后：uncertain 行的 reviewer_*_label/consensus_label 可空，
    但 exclusion_reason 与 consensus_reason 必填；review_status 必须 rejected。
    本测试故意让 review_status=accepted 以触发"must be rejected"错误。
    """
    bad = _minimal_accepted_row(
        stratum="uncertain/occlusion_or_ambiguous",
        proposed_label="0",
        reviewer_1_label="0",
        reviewer_2_label="0",
        consensus_label="0",
        consensus_reason="遮挡下无法定论，希望保留台账但拒绝进 dev。",
        exclusion_reason="遮挡导致无法定论。",
        review_status="accepted",  # 试图让 uncertain 进评估，必须报错
    )
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any(
        "uncertain/occlusion_or_ambiguous" in e
        and "review_status=rejected" in e
        for e in report["errors"]
    )


def test_excluded_stratum_must_be_rejected():
    """excluded/duplicate 即使配 negative label 也必须 review_status=rejected 才能 block。"""
    bad = _minimal_accepted_row(
        stratum="excluded/duplicate",
        proposed_label="0",
        reviewer_1_label="0",
        reviewer_2_label="0",
        consensus_label="0",
        consensus_reason="完全重复图，保留台账但拒绝进 dev。",
        exclusion_reason="SHA256 重复。",
        review_status="accepted",
    )
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any(
        "excluded/duplicate" in e and "review_status=rejected" in e
        for e in report["errors"]
    )


def test_review_status_uncertain_blocks():
    bad = _minimal_accepted_row(review_status="uncertain")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("review_status=uncertain" in e for e in report["errors"])


# ---------------------------------------------------------------------------
# 5. 同一 family+event 跨 split
# ---------------------------------------------------------------------------


def test_same_family_event_cannot_split_across_dev_and_lockbox():
    a = _minimal_accepted_row(sample_id="pos_001", sha256="0" * 64, proposed_split="dev")
    b = _minimal_accepted_row(
        sample_id="pos_002",
        sha256="1" * 64,
        family_id=a["family_id"],
        event_id=a["event_id"],
        proposed_split="lockbox",
    )
    report = validate_ledger([a, b])
    assert report["valid"] is False
    assert any("multiple splits" in e for e in report["errors"])


# ---------------------------------------------------------------------------
# 6. dev 行不可带 lockbox 路径痕迹
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "candidate_path",
    [
        "F:/AI/fire_project/private/blind_val_v1_lockbox/images/foo.jpg",
        "F:/AI/fire_project/private/blind_val_v2_lockbox/images/foo.jpg",
        "F:/data/lockbox/foo.jpg",
    ],
)
def test_dev_sample_with_lockbox_path_hint_is_blocked(candidate_path: str):
    bad = _minimal_accepted_row(candidate_path=candidate_path)
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("lockbox path hint" in e for e in report["errors"])


def test_lockbox_sample_with_lockbox_path_is_allowed():
    """锁箱路径只对 dev 行报错；lockbox split 自身允许 lockbox 路径。"""
    ok = _minimal_accepted_row(
        sample_id="lk_001",
        sha256="9" * 64,
        candidate_path="F:/AI/fire_project/private/blind_val_v2_lockbox/images/lk.jpg",
        proposed_split="lockbox",
    )
    report = validate_ledger([ok])
    assert report["valid"] is True


# ---------------------------------------------------------------------------
# 7. 禁用来源
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source_id",
    [
        "official_competition_train",
        "dfire_archive",
        "blind_val_v1",
        "blind_val_v1_lockbox",
        "q1_train_manifest",
    ],
)
def test_banned_source_id_blocks(source_id: str):
    bad = _minimal_accepted_row(source_id=source_id)
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("banned source_id" in e for e in report["errors"])


def test_missing_source_id_placeholder_blocks():
    bad = _minimal_accepted_row(source_id="n/a")
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("source_id" in e for e in report["errors"])


def test_cli_supports_extra_banned_sources(tmp_path: Path, capsys: pytest.CaptureFixture):
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text(
        ",".join(REQUIRED_FIELDS) + "\n"
        + ",".join(
            [
                "pos_001",
                "F:/x.jpg",
                "0" * 64,
                "forbidden_source",
                "fam",
                "evt",
                "dev",
                "positive/visible_flame_now/clear_flame",
                "1",
                "alice",
                "1",
                "bob",
                "1",
                "1",
                "ok",
                "accepted",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    from scripts.validate_stress_review_ledger import main as cli_main
    rc = cli_main(["--ledger", str(csv_path), "--banned-source-id", "forbidden_source"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "BLOCKED" in captured.err
    payload = json.loads(captured.out)
    assert payload["valid"] is False
    assert any("forbidden_source" in e for e in payload["errors"])


# ---------------------------------------------------------------------------
# R5 回归测试：不传 --banned-source-id 时默认禁用源仍生效
# ---------------------------------------------------------------------------


def _make_csv_row(source_id: str, **overrides) -> str:
    row = {
        "sample_id": "pos_001",
        "candidate_path": "F:/x.jpg",
        "sha256": "0" * 64,
        "source_id": source_id,
        "family_id": "fam",
        "event_id": "evt",
        "proposed_split": "dev",
        "stratum": "positive/visible_flame_now/clear_flame",
        "proposed_label": "1",
        "reviewer_1": "alice",
        "reviewer_1_label": "1",
        "reviewer_2": "bob",
        "reviewer_2_label": "1",
        "consensus_label": "1",
        "consensus_reason": "可见火焰。",
        "review_status": "accepted",
        "exclusion_reason": "",
    }
    row.update(overrides)
    return ",".join(REQUIRED_FIELDS) + "\n" + ",".join(str(row[k]) for k in REQUIRED_FIELDS) + "\n"


def test_cli_default_ban_keeps_builtin_sources_blocked(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    """不传 --banned-source-id 时，内置 BANNED_SOURCE_IDS 仍生效（任务书 R5）。"""
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text(_make_csv_row("official_competition_train"), encoding="utf-8")
    from scripts.validate_stress_review_ledger import main as cli_main
    rc = cli_main(["--ledger", str(csv_path)])
    captured = capsys.readouterr()
    assert rc == 1
    payload = json.loads(captured.out)
    assert payload["valid"] is False
    assert any("official_competition_train" in e for e in payload["errors"])
    assert any("banned source_id" in e for e in payload["errors"])


def test_cli_extra_ban_does_not_relax_defaults(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    """传入额外的 banned-source-id 不得放松默认集合（任务书 R5）。"""
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text(_make_csv_row("dfire_archive"), encoding="utf-8")
    from scripts.validate_stress_review_ledger import main as cli_main
    rc = cli_main(["--ledger", str(csv_path), "--banned-source-id", "some_other_source"])
    captured = capsys.readouterr()
    assert rc == 1
    payload = json.loads(captured.out)
    assert any("dfire_archive" in e for e in payload["errors"])


def test_cli_extra_ban_only_relax_built_ins_when_actually_added(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    """合法的源不应被默认集合误伤。"""
    csv_path = tmp_path / "ledger.csv"
    csv_path.write_text(_make_csv_row("boreal_forest_fire_subset_b"), encoding="utf-8")
    from scripts.validate_stress_review_ledger import main as cli_main
    rc = cli_main(["--ledger", str(csv_path)])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["valid"] is True


# ---------------------------------------------------------------------------
# R6 回归测试：uncertain / excluded 行的标签/双审字段允许为空
# ---------------------------------------------------------------------------


def _uncertain_row(**overrides):
    row = {
        "sample_id": "unc_001",
        "candidate_path": "F:/x.jpg",
        "sha256": "0" * 64,
        "source_id": "boreal_forest_fire_subset_b",
        "family_id": "fam",
        "event_id": "evt",
        "proposed_split": "dev",
        "stratum": "uncertain/occlusion_or_ambiguous",
        "proposed_label": "",  # 允许空
        "reviewer_1": "",       # 允许空
        "reviewer_1_label": "",  # 允许空
        "reviewer_2": "",       # 允许空
        "reviewer_2_label": "",  # 允许空
        "consensus_label": "",   # 允许空
        "consensus_reason": "烟雾遮挡无法判断，保留台账但拒绝。",
        "review_status": "rejected",
        "exclusion_reason": "遮挡导致无法定论。",
    }
    row.update(overrides)
    return row


def test_uncertain_row_with_empty_labels_passes():
    """R6 推荐方案：uncertain 行允许所有标签字段为空，只要 review_status=rejected 且 reason 非空。"""
    report = validate_ledger([_uncertain_row()])
    assert report["valid"] is True
    assert report["accepted_rows"] == 0
    # rejected 行不算 accepted，但 valid=True 表明门禁通过
    assert report["review_status_counts"]["rejected"] == 1


def test_excluded_row_with_empty_labels_passes():
    row = _uncertain_row(
        sample_id="excl_001",
        sha256="1" * 64,
        stratum="excluded/duplicate",
        consensus_reason="完全重复图。",
        exclusion_reason="SHA256 重复。",
    )
    report = validate_ledger([row])
    assert report["valid"] is True
    assert report["accepted_rows"] == 0


def test_uncertain_row_without_exclusion_reason_blocks():
    """rejected 时 exclusion_reason 必填；R6 路径在 stratum 分支内报错。"""
    row = _uncertain_row(exclusion_reason="")
    report = validate_ledger([row])
    assert report["valid"] is False
    assert any("exclusion_reason is empty" in e for e in report["errors"])


def test_uncertain_row_without_consensus_reason_blocks():
    row = _uncertain_row(consensus_reason="")
    report = validate_ledger([row])
    assert report["valid"] is False
    assert any("consensus_reason is empty" in e for e in report["errors"])


def test_uncertain_row_with_accepted_still_blocks():
    """即使字段允许空，accepted + uncertain 仍必须 block。"""
    row = _uncertain_row(review_status="accepted")
    report = validate_ledger([row])
    assert report["valid"] is False
    assert any("must be review_status=rejected" in e for e in report["errors"])


# ---------------------------------------------------------------------------
# 8. UTF-8 与中文原因
# ---------------------------------------------------------------------------


def test_chinese_reason_passes():
    """中文 consensus_reason 不应触发任何错误。"""
    row = _minimal_accepted_row(consensus_reason="火焰像素簇在 8x8 邻域连续 ≥ 4 像素；非夕阳。")
    report = validate_ledger([row])
    assert report["valid"] is True


def test_non_utf8_encoding_blocks_with_format_error(tmp_path: Path):
    bad = tmp_path / "ledger.csv"
    # GBK "严" 字节序列 0xD1 0xCF 不是合法 UTF-8
    bad.write_bytes(b"sample_id,candidate_path\n\xc4\xe3\xba\xc3.jpg,a.jpg\n")
    with pytest.raises(LedgerFormatError):
        validate_ledger_file(bad)


def test_utf8_bom_passes(tmp_path: Path):
    csv_path = tmp_path / "ledger_bom.csv"
    payload = (
        "﻿"  # UTF-8 BOM
        + ",".join(REQUIRED_FIELDS) + "\n"
        + ",".join(
            [
                "pos_001",
                "F:/x.jpg",
                "0" * 64,
                "boreal_forest_fire_subset_b",
                "fam",
                "evt",
                "dev",
                "positive/visible_flame_now/clear_flame",
                "1",
                "alice",
                "1",
                "bob",
                "1",
                "1",
                "可见。",
                "accepted",
                "",
            ]
        )
        + "\n"
    )
    csv_path.write_bytes(payload.encode("utf-8"))
    report = validate_ledger_file(csv_path)
    assert report["valid"] is True


# ---------------------------------------------------------------------------
# 9. JSON 摘要字段稳定
# ---------------------------------------------------------------------------


def test_json_summary_keys_stable():
    row = _minimal_accepted_row()
    report = validate_ledger([row])
    expected_keys = {
        "valid",
        "blocking_errors",
        "warnings",
        "accepted_rows",
        "stratum_counts",
        "label_counts",
        "review_status_counts",
        "split_counts",
        "consensus_agree",
        "consensus_disagree",
        "double_review_rate",
        "errors",
        "warnings_list",
        "reviewable_for_dev_or_lockbox",
    }
    assert expected_keys.issubset(report.keys()), (
        f"missing keys: {expected_keys - set(report.keys())}"
    )


def test_overlong_field_blocks():
    bad = _minimal_accepted_row(consensus_reason="x" * 3000)
    report = validate_ledger([bad])
    assert report["valid"] is False
    assert any("exceed max length" in e for e in report["errors"])


def test_empty_ledger_yields_no_blocking():
    """空台账不视为错误（应当返回 valid=True 且 accepted=0）。"""
    report = validate_ledger([])
    assert report["valid"] is True
    assert report["blocking_errors"] == 0
    assert report["accepted_rows"] == 0
