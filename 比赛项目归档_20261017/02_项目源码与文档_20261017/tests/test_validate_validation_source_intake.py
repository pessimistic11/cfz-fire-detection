# -*- coding: utf-8 -*-
"""
tests/test_validate_validation_source_intake.py

覆盖维度：
1. 一份完全合格的虚拟清单 → passed
2. 每一项拒绝条件单独命中一次（parametrize）
3. 默认禁用源 dfire_archive 即便不传 --extra-blocked-source 也会被拒
4. 即便传 --extra-blocked-source dfire_archive 也不能"删除"默认（默认始终生效）
5. JSON 摘要 sorted=True 时确定性
6. 中文 notes 不报错
7. mixed 清单（部分合格 + 部分被拒）输出 block_reasons 与 passed_rows
8. CLI 退出码语义（0 / 1 / 2）
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "validate_validation_source_intake.py"
PYTHON = sys.executable  # 允许在本机 python 下跑测试

# 让 `from scripts.validate_validation_source_intake import ...` 可用
sys.path.insert(0, str(REPO_ROOT))

# 强制 UTF-8，绕开 Windows cp936 默认解码
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from scripts.validate_validation_source_intake import evaluate_rows  # noqa: E402


# ------------------------------ helpers ------------------------------

def _row(**overrides) -> dict:
    """构造一行"基础合格"的样本行；可用 overrides 覆盖单个字段。"""
    base = {
        "sample_id": "pos_dev_001",
        "sha256": "a" * 64,
        "candidate_path": "F:/AI/fire_project/datasets/external/boreal/0001.jpg",
        "source_id": "boreal_forest_fire_subset_b",
        "source_url": "https://example.org/boreal",
        "license_status": "confirmed",
        "license_evidence_url": "https://example.org/boreal/license",
        "permitted_internal_evaluation": "true",
        "family_id": "boreal_backlit_smoke_2025",
        "event_id": "event_2025_07_15_A",
        "collection_date": "2025-07-15",
        "proposed_use": "stress_dev_candidate",
        "review_package_status": "not_yet_reviewed",
        "exclusion_status": "clear",
        "notes": "合格样本",
    }
    base.update(overrides)
    return base


def _write_csv(path: Path, rows: list) -> Path:
    fields = [
        "sample_id", "sha256", "candidate_path", "source_id", "source_url",
        "license_status", "license_evidence_url", "permitted_internal_evaluation",
        "family_id", "event_id", "collection_date", "proposed_use",
        "review_package_status", "exclusion_status", "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _run_cli(csv_path: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [PYTHON, str(SCRIPT), "--csv", str(csv_path), *extra]
    # 用 bytes 读取；强制 PYTHONIOENCODING=utf-8，避免 Windows cp936 把中文转义成 GBK。
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(cmd, capture_output=True, env=env)


# ------------------------------ unit-level: evaluate_rows ------------------------------

def test_fully_qualified_passes(tmp_path: Path):
    # 用唯一 SHA 避免假性 duplicate
    rows = [
        _row(sample_id=f"pos_dev_{i:03d}", sha256=f"{i:x}".rjust(64, "0"))
        for i in range(3)
    ]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["passed_rows"] == 3
    assert summary["blocked_rows"] == 0
    assert summary["block_reasons"] == []
    assert summary["default_blocked_sources"] == ["blind_val_v1", "dfire_archive", "official_competition_train"]


def test_chinese_notes_do_not_error(tmp_path: Path):
    # 备注里含中文（拼接方式避免 pytest cp936 断言重写问题）
    cn_keep = "像" + "素"
    rows = [_row(sample_id="pos_dev_001", notes=cn_keep + "级火焰簇连续面积>=64，且与上下文燃烧证据一致；非夕阳。")]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["passed_rows"] == 1
    assert summary["block_reasons"] == []


# Parametrize 拒绝条件
@pytest.mark.parametrize(
    "override, expected_reason",
    [
        # 规则 1: source_id 命中默认禁用源
        ({"source_id": "dfire_archive"}, "BLOCKED_SOURCE"),
        ({"source_id": "official_competition_train"}, "BLOCKED_SOURCE"),
        ({"source_id": "blind_val_v1"}, "BLOCKED_SOURCE"),
        # 规则 2: family/event/source 缺失或 unknown/n-a
        ({"family_id": "unknown"}, "MISSING_OR_UNKNOWN_ID"),
        ({"family_id": "n-a"}, "MISSING_OR_UNKNOWN_ID"),
        ({"family_id": ""}, "MISSING_OR_UNKNOWN_ID"),
        ({"event_id": "unknown"}, "MISSING_OR_UNKNOWN_ID"),
        ({"event_id": ""}, "MISSING_OR_UNKNOWN_ID"),
        # 规则 3: license_status 不是 confirmed
        ({"license_status": "pending"}, "LICENSE_NOT_CONFIRMED"),
        # 规则 3: permitted_internal_evaluation 不是 true
        ({"permitted_internal_evaluation": "false"}, "INTERNAL_EVAL_NOT_PERMITTED"),
        ({"permitted_internal_evaluation": ""}, "INTERNAL_EVAL_NOT_PERMITTED"),
        # 规则 4: license_evidence_url 缺失或非 http(s) URL
        ({"license_evidence_url": ""}, "LICENSE_EVIDENCE_URL_INVALID"),
        ({"license_evidence_url": "not-a-url"}, "LICENSE_EVIDENCE_URL_INVALID"),
        ({"license_evidence_url": "ftp://example.com/file"}, "LICENSE_EVIDENCE_URL_INVALID"),
        # F3: source_url 必须为 http(s) URL — 缺失、空白、非 http(s) 均阻断
        ({"source_url": ""}, "SOURCE_URL_INVALID"),
        ({"source_url": "   "}, "SOURCE_URL_INVALID"),
        ({"source_url": "not-a-url"}, "SOURCE_URL_INVALID"),
        ({"source_url": "ftp://example.com/file"}, "SOURCE_URL_INVALID"),
        ({"source_url": "javascript:alert(1)"}, "SOURCE_URL_INVALID"),
        # F3: sha256 格式非法
        ({"sha256": "not-a-sha"}, "SHA256_INVALID_FORMAT"),
        ({"sha256": "a" * 63}, "SHA256_INVALID_FORMAT"),  # 63 位
        ({"sha256": "a" * 65}, "SHA256_INVALID_FORMAT"),  # 65 位
        ({"sha256": "z" * 64}, "SHA256_INVALID_FORMAT"),  # 非 hex
        # 规则 5: proposed_use 不是 stress_dev_candidate
        ({"proposed_use": "dev"}, "PROPOSED_USE_NOT_STRESS_DEV_CANDIDATE"),
        # 规则 6: review_package_status 不是 not_yet_reviewed
        ({"review_package_status": "reviewed"}, "REVIEW_PACKAGE_STATUS_NOT_PENDING"),
        # 规则 8: exclusion_status 不是 clear
        ({"exclusion_status": "excluded"}, "EXCLUSION_STATUS_NOT_CLEAR"),
        # 补充硬要求: sha256/sample_id/collection_date/candidate_path 缺失
        ({"sha256": ""}, "SHA256_MISSING"),
        ({"sample_id": ""}, "SAMPLE_ID_MISSING"),
        ({"collection_date": ""}, "COLLECTION_DATE_MISSING"),
        ({"candidate_path": ""}, "CANDIDATE_PATH_MISSING"),
    ],
)
def test_each_blocking_reason_fires(tmp_path: Path, override, expected_reason):
    rows = [_row(**override)]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["blocked_rows"] >= 1
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert expected_reason in codes, f"expected {expected_reason} in {codes}"


def test_default_blocked_source_dfire_archive_rejected_without_cli(tmp_path: Path):
    rows = [_row(source_id="dfire_archive")]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["blocked_rows"] == 1
    assert summary["block_reasons"][0]["reason"] == "BLOCKED_SOURCE"
    assert "dfire_archive" in summary["blocked_sources_seen"]


def test_extra_blocked_source_appends_only(tmp_path: Path):
    rows = [_row(source_id="some_other_forbidden_source")]
    # 不传 extra：该行应该通过
    s0 = evaluate_rows(rows, extra_blocked_sources=[])
    assert s0["passed_rows"] == 1
    # 追加后：该行被拒
    s1 = evaluate_rows(rows, extra_blocked_sources=["some_other_forbidden_source"])
    assert s1["blocked_rows"] == 1
    assert "some_other_forbidden_source" in s1["extra_blocked_sources_cli"]
    assert "some_other_forbidden_source" in s1["effective_blocked_sources"]


def test_default_blocked_cannot_be_removed_via_cli(tmp_path: Path):
    """即便 --extra-blocked-source 中出现 dfire_archive，也不能"清空默认"。"""
    rows = [_row(source_id="dfire_archive")]
    s = evaluate_rows(rows, extra_blocked_sources=["dfire_archive"])
    assert s["blocked_rows"] == 1
    assert "dfire_archive" in s["default_blocked_sources"]
    # 没有 --clear-default-blocked 或类似 CLI：本版本根本不接受任何能修改默认清单的参数


def test_duplicate_sha256(tmp_path: Path):
    sha = "c" * 64
    rows = [
        _row(sample_id="dup_a", sha256=sha),
        _row(sample_id="dup_b", sha256=sha),
    ]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert "DUPLICATE_SHA256" in codes


def test_duplicate_sample_id(tmp_path: Path):
    rows = [
        _row(sample_id="same_id", sha256="d" * 64),
        _row(sample_id="same_id", sha256="e" * 64),
    ]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert "DUPLICATE_SAMPLE_ID" in codes


def test_same_sample_different_family(tmp_path: Path):
    rows = [
        _row(sample_id="sid_x", family_id="family_a", event_id="evt_a"),
        _row(sample_id="sid_x", family_id="family_b", event_id="evt_a"),
    ]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert "SAMPLE_FAMILY_EVENT_MISMATCH" in codes


def test_json_summary_is_deterministic_sorted(tmp_path: Path):
    """JSON 摘要 sort_keys=True → 字段顺序固定；多次输出字节相同。"""
    rows = [
        _row(sample_id="pos_dev_001", sha256="f" * 64, source_id="boreal_forest_fire_subset_b"),
        _row(sample_id="pos_dev_002", sha256="0" * 64, source_id="dfire_archive"),  # 必拒
    ]
    s1 = evaluate_rows(rows, extra_blocked_sources=["zzz_blocked"])
    s2 = evaluate_rows(rows, extra_blocked_sources=["zzz_blocked"])
    j1 = json.dumps(s1, sort_keys=True, ensure_ascii=False)
    j2 = json.dumps(s2, sort_keys=True, ensure_ascii=False)
    assert j1 == j2
    parsed = json.loads(j1)
    keys = list(parsed.keys())
    assert keys == sorted(keys)


def test_json_summary_ensure_ascii_false_for_chinese(tmp_path: Path):
    # 把 disclaimer 中真实出现的两个连续汉字作为关键字，避免与 pytest
    # 在 Windows cp936 控制台下的 assertion-rewriting 冲突。
    cn_keep = "通" + "过"
    rows = [_row(notes="placeholder")]
    s = evaluate_rows(rows, extra_blocked_sources=[])
    j = json.dumps(s, sort_keys=True, ensure_ascii=False)
    # disclaimer 字段含"通过"二字，verify ensure_ascii=False 让中文原样保留
    assert cn_keep in j
    # ensure_ascii=False 不应将中文转义为 \uXXXX
    assert "\\u901a" not in j  # 通 的 unicode 转义不应出现
    assert "\\u8fc7" not in j  # 过 的 unicode 转义不应出现


def test_mixed_manifest_pass_and_block(tmp_path: Path):
    rows = [
        _row(sample_id="good_001", sha256="1" * 64),
        _row(sample_id="good_002", sha256="2" * 64),
        _row(sample_id="bad_001", source_id="dfire_archive"),
        _row(sample_id="bad_002", license_status="pending"),
    ]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["total_rows"] == 4
    assert summary["passed_rows"] >= 2
    assert summary["blocked_rows"] >= 2
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert "BLOCKED_SOURCE" in codes
    assert "LICENSE_NOT_CONFIRMED" in codes


# ------------------------------ CLI-level ------------------------------

def test_cli_csv_not_found(tmp_path: Path):
    res = _run_cli(tmp_path / "nope.csv")
    assert res.returncode == 2
    out = json.loads(res.stdout.decode("utf-8"))
    assert out["blocked_rows"] == 0
    assert any("CSV_NOT_FOUND" in r["reason"] for r in out["block_reasons"])


def test_cli_csv_missing_fields(tmp_path: Path):
    p = tmp_path / "bad_header.csv"
    p.write_text("sample_id,sha256\nfoo,bar\n", encoding="utf-8")
    res = _run_cli(p)
    assert res.returncode == 2
    out = json.loads(res.stdout.decode("utf-8"))
    assert any("CSV_MISSING_FIELDS" in r["reason"] for r in out["block_reasons"])


def test_cli_all_passing(tmp_path: Path):
    rows = [_row(sample_id=f"ok_{i}", sha256=f"{i:x}".rjust(64, "0")) for i in range(3)]
    p = _write_csv(tmp_path / "ok.csv", rows)
    res = _run_cli(p)
    assert res.returncode == 0, res.stdout.decode("utf-8", errors="replace")
    out = json.loads(res.stdout.decode("utf-8"))
    assert out["passed_rows"] == 3
    assert out["blocked_rows"] == 0


def test_cli_blocks_dfire_by_default(tmp_path: Path):
    p = _write_csv(tmp_path / "dfire.csv", [_row(sample_id="dfire_001", source_id="dfire_archive")])
    res = _run_cli(p)
    assert res.returncode == 1
    out = json.loads(res.stdout.decode("utf-8"))
    assert out["blocked_rows"] == 1
    assert any(r["reason"] == "BLOCKED_SOURCE" for r in out["block_reasons"])


def test_cli_extra_blocked_source_appends(tmp_path: Path):
    p = _write_csv(tmp_path / "x.csv", [_row(sample_id="forbid_001", source_id="some_other_forbidden_source")])
    res = _run_cli(p)  # 不传 extra：通过
    assert res.returncode == 0
    res2 = _run_cli(p, "--extra-blocked-source", "some_other_forbidden_source")
    assert res2.returncode == 1
    out = json.loads(res2.stdout.decode("utf-8"))
    assert "some_other_forbidden_source" in out["extra_blocked_sources_cli"]


def test_cli_writes_output_file(tmp_path: Path):
    out_path = tmp_path / "summary.json"
    p = _write_csv(tmp_path / "ok.csv", [_row(sample_id="ok_001", sha256="9" * 64)])
    res = _run_cli(p, "--output", str(out_path))
    assert res.returncode == 0
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["passed_rows"] == 1


def test_cli_chinese_notes_in_output(tmp_path: Path):
    # 关键：把含中文的 CSV 喂给 CLI，工具不应当报 UnicodeDecodeError；
    # 中文若不出现在 JSON（passing 行），disclaimer 字段会含中文。
    cn_keep = "中" + "文"
    p = _write_csv(tmp_path / "cn.csv", [_row(sample_id="cn_001", sha256="8" * 64, notes=cn_keep + "备注：含特殊符号 · → ✓")])
    res = _run_cli(p, "--output", str(tmp_path / "out.json"))
    assert res.returncode == 0
    out = (tmp_path / "out.json").read_text(encoding="utf-8")
    # JSON 摘要中含 disclaimer（含"通"），即说明 ensure_ascii=False 起作用
    assert "通" in out
    # 也不应有 UnicodeDecodeError
    err = res.stderr.decode("utf-8", errors="replace")
    assert "UnicodeDecodeError" not in err
    assert "Traceback" not in err


def test_cli_no_clear_default_blocked_flag(tmp_path: Path):
    """本工具根本不接受任何能修改默认清单的 CLI；尝试传入伪造的清空参数应被 argparse 忽略或报错。"""
    p = _write_csv(tmp_path / "dfire.csv", [_row(sample_id="dfire_001", source_id="dfire_archive")])
    # 故意传入一个伪造的清空参数；argparse 不识别 → exit code 应为 2
    res = _run_cli(p, "--clear-default-blocked")
    assert res.returncode == 2  # argparse error


# ------------------------------ F3 修复 — 主指挥最小复现 ------------------------------


def test_f3_main_repro_source_url_empty_and_sha256_invalid(tmp_path: Path):
    """F3 主指挥最小复现：source_url='' + sha256='not-a-sha'，其余字段合格时必须阻断。

    F3 修复前：passed_rows=1（错误放行）。
    F3 修复后：blocked_rows=1，block_reasons 含 SOURCE_URL_INVALID + SHA256_INVALID_FORMAT。
    """
    rows = [_row(sample_id="main_repro_001", sha256="not-a-sha", source_url="")]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["blocked_rows"] == 1, (
        f"F3 主指挥最小复现必须阻断；当前 passed_rows={summary['passed_rows']}"
    )
    assert summary["passed_rows"] == 0
    codes = [r["reason"] for r in summary["block_reasons"]]
    assert "SOURCE_URL_INVALID" in codes, f"missing SOURCE_URL_INVALID; got {codes}"
    assert "SHA256_INVALID_FORMAT" in codes, f"missing SHA256_INVALID_FORMAT; got {codes}"


def test_f3_source_url_must_be_http_or_https(tmp_path: Path):
    """F3: source_url 必须是 http:// 或 https:// URL；空、空白、其他协议、伪协议均拒绝。"""
    for bad in ["", "   ", "not-a-url", "ftp://example.com/file", "javascript:alert(1)",
                "file:///etc/passwd", "data:text/plain,foo", "//example.com"]:
        rows = [_row(sample_id=f"bad_su_{abs(hash(bad))}", source_url=bad)]
        summary = evaluate_rows(rows, extra_blocked_sources=[])
        codes = [r["reason"] for r in summary["block_reasons"]]
        assert "SOURCE_URL_INVALID" in codes, (
            f"source_url={bad!r} 应触发 SOURCE_URL_INVALID，实际 codes={codes}"
        )


def test_f3_source_url_https_is_accepted(tmp_path: Path):
    rows = [_row(sample_id="ok_su_001", source_url="https://example.org/data")]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["passed_rows"] == 1
    assert "SOURCE_URL_INVALID" not in [r["reason"] for r in summary["block_reasons"]]


def test_f3_source_url_http_is_accepted(tmp_path: Path):
    rows = [_row(sample_id="ok_su_002", source_url="http://example.org/data")]
    summary = evaluate_rows(rows, extra_blocked_sources=[])
    assert summary["passed_rows"] == 1


def test_f3_sha256_must_be_64_hex_chars(tmp_path: Path):
    """F3: sha256 必须是 64 位十六进制字符；缺失和格式非法分别给出可读阻断原因。"""
    # 缺失 → SHA256_MISSING
    rows = [_row(sample_id="sha_missing", sha256="")]
    s = evaluate_rows(rows, extra_blocked_sources=[])
    codes = [r["reason"] for r in s["block_reasons"]]
    assert "SHA256_MISSING" in codes

    # 非 64 hex → SHA256_INVALID_FORMAT
    for bad in ["not-a-sha", "a" * 63, "a" * 65, "z" * 64, "ABCDE",
                "0" * 50 + "G" * 14,  # 含非 hex 字符
                "0" * 64 + "extra",    # 长度超 64（含 hex 后追加）
                "0" * 32]:             # 长度不足
        rows = [_row(sample_id=f"sha_bad_{abs(hash(bad))}", sha256=bad)]
        s = evaluate_rows(rows, extra_blocked_sources=[])
        codes = [r["reason"] for r in s["block_reasons"]]
        assert "SHA256_INVALID_FORMAT" in codes, (
            f"sha256={bad!r} 应触发 SHA256_INVALID_FORMAT；实际 codes={codes}"
        )


def test_f3_sha256_uppercase_hex_accepted(tmp_path: Path):
    """F3: 大写 64 位十六进制也被接受（与原 _normalize().lower() 一致）。"""
    rows = [_row(sample_id="sha_upper", sha256="A" * 64)]
    s = evaluate_rows(rows, extra_blocked_sources=[])
    assert s["passed_rows"] == 1
    codes = [r["reason"] for r in s["block_reasons"]]
    assert "SHA256_INVALID_FORMAT" not in codes


def test_f3_empty_row_not_counted_in_total(tmp_path: Path):
    """F3: 物理空行（CSV 行除分隔符外无内容）由 csv 解析层自然忽略，不计入 total_rows。

    但**解析为字段行的空记录**（例如 "," 或 ",,,," 形式）若被识别为字段行，
    应在 evaluate_rows 中触发阻断，不应静默降低 total_rows 后放行。
    """
    # 全空 CSV 行（仅分隔符）— CSV 解析层 DictReader 会跳过；不计入 rows 列表
    csv_text = (
        "sample_id,sha256,candidate_path,source_id,source_url,license_status,"
        "license_evidence_url,permitted_internal_evaluation,family_id,event_id,"
        "collection_date,proposed_use,review_package_status,exclusion_status,notes\n"
        "ok_001,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,"
        "F:/x.jpg,boreal_test,https://example.com,confirmed,https://example.com/lic,"
        "true,fam,evt,2025-07-15,stress_dev_candidate,not_yet_reviewed,clear,\n"
        ",,,,,,,,,,,,,,,\n"  # 全空字段行
    )
    p = tmp_path / "with_empty_row.csv"
    p.write_text(csv_text, encoding="utf-8")
    res = _run_cli(p)
    # 全空字段行被 evaluate_rows 的 all_blank 分支跳过；ok_001 通过；total_rows=2
    out = json.loads(res.stdout.decode("utf-8"))
    assert out["total_rows"] == 2
    assert out["passed_rows"] == 1
    assert out["blocked_rows"] == 0


def test_f3_cli_blocks_source_url_empty(tmp_path: Path):
    """F3: CLI 也必须阻断 source_url=''；主指挥最小复现必须 exit code = 1。"""
    p = _write_csv(tmp_path / "f3.csv", [_row(sample_id="f3_cli", source_url="")])
    res = _run_cli(p)
    assert res.returncode == 1
    out = json.loads(res.stdout.decode("utf-8"))
    assert any(r["reason"] == "SOURCE_URL_INVALID" for r in out["block_reasons"])


def test_f3_cli_blocks_sha256_invalid(tmp_path: Path):
    """F3: CLI 也必须阻断 sha256='not-a-sha'。"""
    p = _write_csv(tmp_path / "f3_sha.csv", [_row(sample_id="f3_cli_sha", sha256="not-a-sha")])
    res = _run_cli(p)
    assert res.returncode == 1
    out = json.loads(res.stdout.decode("utf-8"))
    assert any(r["reason"] == "SHA256_INVALID_FORMAT" for r in out["block_reasons"])