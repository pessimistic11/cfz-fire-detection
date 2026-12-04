# Indoor Fire Smoke Clean Builder 实施计划（2026-07-26）

> 设计 Spec：`docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`
>
> 执行约束：在已有脏工作区原地推进；不创建 worktree、不清理脏工作区、不自动 commit / push。
> 绝不动历史权重、`scripts/yolo_repro_db.py::EXPECTED_SHA`、`configs/candidates_val.yaml` 或已 commit 的 fact report。
> 每任务结束先跑 `git diff -- <本任务文件>` 自审，再继续下一任务。

## File Structure

### Create

- `scripts/indoor_clean/__init__.py` — package marker + version
- `scripts/indoor_clean/safety.py` — 安全路径守卫（与 lineage safety 同款禁止段）
- `scripts/indoor_clean/sha.py` — SHA-256 流式哈希 + canonical JSON
- `scripts/indoor_clean/source_id.py` — Roboflow 文件名 → 16-hex source_id 解析
- `scripts/indoor_clean/dhash.py` — 复用 `scripts/build_validation_exclusion_index.py::dhash64_file` 的 64-bit dHash + hamming distance
- `scripts/indoor_clean/labels.py` — YOLO 行校验 + image-level 映射
- `scripts/indoor_clean/family.py` — source-ID canonical 选择优先级（spec §2.6）
- `scripts/indoor_clean/split.py` — deterministic 80/20 split by blake2b hash
- `scripts/indoor_clean/manifest.py` — manifest.csv + split_summary.json + manifest_sha256.txt 写出
- `scripts/indoor_clean/pipeline.py` — 7-step orchestrator
- `scripts/indoor_clean/report.py` — 人类可读报告 + 跨语料 SHA 报告
- `scripts/build_indoor_clean.py` — CLI（argparse, 与 lineage CLI 风格一致）
- `tests/test_indoor_clean_safety.py`
- `tests/test_indoor_clean_sha.py`
- `tests/test_indoor_clean_source_id.py`
- `tests/test_indoor_clean_dhash.py`
- `tests/test_indoor_clean_labels.py`
- `tests/test_indoor_clean_family.py`
- `tests/test_indoor_clean_split.py`
- `tests/test_indoor_clean_manifest.py`
- `tests/test_indoor_clean_pipeline.py`
- `tests/test_indoor_clean_cli.py`
- `docs/datasets/indoor_clean_builder_20260726.md` — 完工报告

### Modify

- 不修改任何已有文件（除最终 git diff 阶段）。

### Explicitly read-only

- `F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke/**`
- `F:/AI/fire_project/datasets/fire_yolo/**`（仅作为跨 SHA 检查对象）
- `scripts/build_validation_exclusion_index.py`（仅 import `dhash64_file`）
- `scripts/yolo_repro_db.py`、`configs/candidates_val.yaml`、`configs/yolo_lineage_audit.yaml`
- 所有 `docs/coordination/`、`docs/datasets/` 已存在的报告（仅 read + cite）

### Explicitly forbidden

- 任何读取 `blind_val_v1` / `blind_val_v2` / `blind_val_v2_lockbox` / `stress_blind_v1` / `lockbox` / `openfire` 内容。
- 任何 torch / ultralytics / transformers / 模型加载。
- 任何上传 / scp / 云盒动作。

---

## Task 1 — Package skeleton + safety

**Files:**
- Create: `scripts/indoor_clean/__init__.py`
- Create: `scripts/indoor_clean/safety.py`
- Test: `tests/test_indoor_clean_safety.py`

- [ ] **Step 1**: 写失败测试
```python
import pytest
from scripts.indoor_clean.safety import ForbiddenPathRefused, guard_root, scan_for_forbidden

def test_guard_root_refuses_blind_segments():
    with pytest.raises(ForbiddenPathRefused):
        guard_root("F:/AI/fire_project/datasets/blind_val_v1")

def test_guard_root_accepts_indoor_pool():
    # 不抛异常
    guard_root("F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke")

def test_scan_for_forbidden_returns_no_hits_on_clean_path():
    hits = scan_for_forbidden(["data/training/indoor_clean_train/images/foo.jpg"])
    assert hits == []
```

- [ ] **Step 2**: 实现 `safety.py`（同款 forbidden_segments；allowed_root = 父目录）
- [ ] **Step 3**: 跑测试 — green

## Task 2 — SHA + canonical JSON

**Files:**
- Create: `scripts/indoor_clean/sha.py`
- Test: `tests/test_indoor_clean_sha.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.sha import stream_sha256, canonical_json_bytes

def test_stream_sha256_matches_hashlib():
    # 与 hashlib.sha256 在 4 KB 内容上一致
def test_canonical_json_is_key_sorted_utf8_lf():
    assert canonical_json_bytes({"b": 1, "a": "火"}) == b'{"a":"\xe7\x81\xab","b":1}\n'
```

- [ ] **Step 2**: 实现 stream_sha256 + canonical_json_bytes（与 lineage core 同样规范）
- [ ] **Step 3**: 跑测试 — green

## Task 3 — source-ID 解析

**Files:**
- Create: `scripts/indoor_clean/source_id.py`
- Test: `tests/test_indoor_clean_source_id.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.source_id import parse_roboflow_stem

def test_parses_standard_roboflow_filename():
    stem = "fire_tlm_1vv00037_jpeg.rf.50e6a1b56f6e17b6b0391c10cd0adb35"
    assert parse_roboflow_stem(stem) == "50e6a1b56f6e17b6"

def test_rejects_non_hex_32():
    with pytest.raises(ValueError):
        parse_roboflow_stem("foo.rf.zzzzzzz")

def test_rejects_no_rf_marker():
    with pytest.raises(ValueError):
        parse_roboflow_stem("foo.jpg")
```

- [ ] **Step 2**: 实现解析器（regex `\.rf\.([0-9a-f]{32})\.`）
- [ ] **Step 3**: 跑测试 — green

## Task 4 — dHash + hamming

**Files:**
- Create: `scripts/indoor_clean/dhash.py`
- Test: `tests/test_indoor_clean_dhash.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.dhash import dhash64_file, hamming64, is_near_duplicate

def test_hamming64_counts_set_bits():
    assert hamming64(0x0000000000000000, 0xFFFFFFFFFFFFFFFF) == 64

def test_is_near_duplicate_at_threshold():
    # 4 bit differences → True
    assert is_near_duplicate(0x0, 0xF, threshold=4) is True
    # 5 bit differences → False
    assert is_near_duplicate(0x0, 0x1F, threshold=4) is False

def test_dhash64_file_returns_16_hex_chars(tmp_path):
    img = tmp_path / "x.jpg"
    # 写入一张最小合法 JPEG
    ...
    assert len(dhash64_file(img)) == 16
```

- [ ] **Step 2**: 复用 `scripts/build_validation_exclusion_index.py::dhash64_file`（import）+ 自写 hamming64
- [ ] **Step 3**: 跑测试 — green

## Task 5 — labels + image-level mapping

**Files:**
- Create: `scripts/indoor_clean/labels.py`
- Test: `tests/test_indoor_clean_labels.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.labels import parse_yolo_label, image_level_label, rewrite_yolo_label

def test_parse_yolo_line_valid():
    cls, cx, cy, w, h = parse_yolo_label("1 0.5 0.5 0.2 0.3")
    assert (cls, cx, cy, w, h) == (1, 0.5, 0.5, 0.2, 0.3)

def test_image_level_1_when_any_fire_bbox():
    rows = ["1 0.5 0.5 0.2 0.3", "0 0.1 0.1 0.05 0.05"]
    assert image_level_label(rows) == 1

def test_image_level_0_when_only_smoke():
    rows = ["0 0.1 0.1 0.05 0.05"]
    assert image_level_label(rows) == 0

def test_image_level_quarantine_when_empty():
    rows = []
    assert image_level_label(rows) == "quarantine"

def test_rewrite_yolo_label_keeps_fire_only_remapped_to_0():
    rows = ["1 0.5 0.5 0.2 0.3", "0 0.1 0.1 0.05 0.05"]
    rewritten = rewrite_yolo_label(rows)
    assert rewritten == ["0 0.5 0.5 0.2 0.3"]
```

- [ ] **Step 2**: 实现 parse / map / rewrite
- [ ] **Step 3**: 跑测试 — green

## Task 6 — family canonical 选择

**Files:**
- Create: `scripts/indoor_clean/family.py`
- Test: `tests/test_indoor_clean_family.py`

- [ ] **Step 1**: 写失败测试
```python
def test_canonical_picks_highest_resolution():
    candidates = [
        {"path": "a.jpg", "w": 100, "h": 100, "has_fire": False},
        {"path": "b.jpg", "w": 200, "h": 200, "has_fire": False},
    ]
    assert pick_canonical(candidates) == "b.jpg"

def test_canonical_prefers_fire_when_resolution_equal():
    candidates = [
        {"path": "a.jpg", "w": 100, "h": 100, "has_fire": False},
        {"path": "b.jpg", "w": 100, "h": 100, "has_fire": True},
    ]
    assert pick_canonical(candidates) == "b.jpg"

def test_canonical_lexical_tiebreak():
    candidates = [
        {"path": "z.jpg", "w": 100, "h": 100, "has_fire": True},
        {"path": "a.jpg", "w": 100, "h": 100, "has_fire": True},
    ]
    assert pick_canonical(candidates) == "a.jpg"
```

- [ ] **Step 2**: 实现 spec §2.6 的 6 步优先级
- [ ] **Step 3**: 跑测试 — green

## Task 7 — deterministic 80/20 split

**Files:**
- Create: `scripts/indoor_clean/split.py`
- Test: `tests/test_indoor_clean_split.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.split import assign_split, summarize_split

def test_assign_split_is_deterministic_with_same_salt():
    source_ids = ["abc" + format(i, "013x") for i in range(1000)]
    a = assign_split(source_ids, salt="indoor_clean_2026_07_26")
    b = assign_split(source_ids, salt="indoor_clean_2026_07_26")
    assert a == b

def test_assign_split_is_different_with_different_salt():
    source_ids = ["abc" + format(i, "013x") for i in range(1000)]
    a = assign_split(source_ids, salt="salt_A")
    b = assign_split(source_ids, salt="salt_B")
    assert a != b

def test_assign_split_distribution_near_80_20():
    source_ids = ["abc" + format(i, "013x") for i in range(10000)]
    counts = summarize_split(assign_split(source_ids, salt="x"))
    # 80% tolerance ±2pp
    assert 7800 <= counts["train"] <= 8200
    assert 1800 <= counts["holdout"] <= 2200

def test_assign_split_uses_blake2b_not_python_hash():
    # Python hash() 是 seed 随机；本测试验证结果在重启 Python 后仍稳定
    # 只需把 a 计算两遍并 assert a == a（trivial）改用 OS-level 不变量
    ...
```

- [ ] **Step 2**: 实现 `blake2b(source_id + salt, digest_size=8).hexdigest()`，取 mod 100
- [ ] **Step 3**: 跑测试 — green

## Task 8 — manifest 输出

**Files:**
- Create: `scripts/indoor_clean/manifest.py`
- Test: `tests/test_indoor_clean_manifest.py`

- [ ] **Step 1**: 写失败测试
```python
from scripts.indoor_clean.manifest import build_manifest_row, write_manifest_csv

def test_manifest_row_format(tmp_path):
    row = build_manifest_row(
        relative_path="images/a__b.jpg",
        sha256="x"*64, dhash64="0"*16, label=1, source_id="abc",
        family="indoor", split="train", imgsz=(200, 200), box_count=2,
    )
    fields = row.split(",")
    assert fields[0] == "images/a__b.jpg"
    assert fields[3] == "1"  # label

def test_manifest_sha_changes_with_content(tmp_path):
    write_manifest_csv(tmp_path / "m.csv", [row_a, row_b])
    write_manifest_csv(tmp_path / "m2.csv", [row_a, row_c])
    assert (tmp_path / "m.csv.sha256").read_text() != (tmp_path / "m2.csv.sha256").read_text()
```

- [ ] **Step 2**: 实现
- [ ] **Step 3**: 跑测试 — green

## Task 9 — pipeline orchestrator

**Files:**
- Create: `scripts/indoor_clean/pipeline.py`
- Test: `tests/test_indoor_clean_pipeline.py`

- [ ] **Step 1**: 写失败测试
```python
def test_pipeline_runs_end_to_end_on_fixture(tmp_path):
    # 构造 4 张 fake Indoor jpg + label，验证 manifest / split_summary / quarantine 写出
```

- [ ] **Step 2**: 串起 step 1-8
- [ ] **Step 3**: 跑测试 — green

## Task 10 — CLI

**Files:**
- Create: `scripts/build_indoor_clean.py`
- Test: `tests/test_indoor_clean_cli.py`

- [ ] **Step 1**: 写失败测试
```python
def test_cli_dry_run_emits_report(capsys, tmp_path):
    # run main() with --dry-run; expect non-zero output dir to NOT exist
```

- [ ] **Step 2**: argparse subcommand
- [ ] **Step 3**: 跑测试 — green

## Task 11 — Full pytest + dry-run on real Indoor pool

- [ ] **Step 1**: `python -m pytest tests/test_indoor_clean_*.py -q` — 全绿
- [ ] **Step 2**: `python -m pytest tests/ -q` — 670+ passed (旧 lineage 测试不破)
- [ ] **Step 3**: `python scripts/build_indoor_clean.py --dry-run --source-pool ...` — 输出 dry-run 报告，不写入 train/holdout
- [ ] **Step 4**: 把 dry-run 报告交给 Leader review

## Task 12 — 真实写入 + 报告（必须 Leader 授权后才执行）

**前置条件**：Task 11 dry-run 报告通过 Leader review。

- [ ] **Step 1**: `python scripts/build_indoor_clean.py --source-pool ... --train-out ... --holdout-out ... --salt indoor_clean_2026_07_26 --cross-sha-pool F:/AI/fire_project/datasets/fire_yolo/images`
- [ ] **Step 2**: 验证 `manifest_sha256.txt` 与 `split_summary.json` 内容一致
- [ ] **Step 3**: 写 `docs/datasets/indoor_clean_builder_20260726.md`
- [ ] **Step 4**: 写 `docs/coordination/indoor_clean_builder_fact_report_20260726.md`

## Done Criterion

- [ ] pytest 全套 670+N passed, 9 skipped
- [ ] repro_check_yolo.py 40/40 OK（不变）
- [ ] lineage audit 仍 `safe_for_evaluation=false` 但 6 个 B 层裁决不变
- [ ] 不修改 `EXPECTED_SHA` / `candidates_val.yaml` / 任何历史权重
- [ ] 不上传、不推送、不批量暂存
- [ ] 完工报告含 manifest SHA-256、split_summary JSON、quarantine 列表、near_dup 簇、跨语料 SHA 检查结果

—— Task 1-11 完成后再开 Task 12；每任务结束 git diff 限本任务文件。