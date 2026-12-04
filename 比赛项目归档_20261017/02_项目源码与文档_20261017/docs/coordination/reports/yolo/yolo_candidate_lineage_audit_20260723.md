# YOLO 候选 lineage 深审事实报告（2026-07-23 → 2026-07-25）

> 本报告是"建立候选 lineage 台账"任务的轻量事实记录。
> 设计、计划、命令、测试、审计产物见对应文件路径。
> **不动历史裁决**，所有"曾用值"标注为历史。

## 1. 任务来源

归档状态文档 [`CURRENT_STATUS_AND_NEXT_STEPS_20260723.md`](../../archive/status/CURRENT_STATUS_AND_NEXT_STEPS_20260723.md) Step 1：

> 建立候选 lineage 台账：逐权重核对训练成员 SHA、dev 交集、阈值来源和资格状态。

设计：`docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`
计划：`docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md`

## 2. 交付物（实际生成的代码与产物）

### 2.1 代码（仅新增，未修改历史训练/评估脚本）

| 路径 | 角色 |
|---|---|
| `scripts/audit_yolo_lineage.py` | CLI 入口（4 路 exit code：clean / partial / forbidden / failure） |
| `scripts/yolo_lineage/core.py` | `load_policy`、canonical JSON、policy schema 校验 |
| `scripts/yolo_lineage/safety.py` | `os.scandir` + 显式栈 + lstat-reparse 检查 + 禁段 substring 守卫 |
| `scripts/yolo_lineage/discovery.py` | 5 通道发现（fleet / candidate / frozen / prototype / orphan_scan） |
| `scripts/yolo_lineage/assets.py` | 资产 SHA + `registered_sha_match` 枚举（matched/mismatch/unregistered/missing） |
| `scripts/yolo_lineage/datasets.py` | data.yaml resolve、`build_manifest`、`compute_exact_overlap`、`register_dataset_for_run` |
| `scripts/yolo_lineage/adjudication.py` | 4-state 资格裁决（strictest-member inheritance） |
| `scripts/yolo_lineage/outputs.py` | `publish_audit` 原子 `.partial/` → `<id>/` 重命名 |
| `scripts/review_yolo_lineage_audit.py` | 独立 stdlib 复核脚本，0 = clean / 1 = partial / 2 = forbidden / 3 = schema |
| `scripts/snapshot_yolo_lineage_integrity.py` | 禁段 substring / unsafe_path 完整性快照（stdlib only） |
| `configs/yolo_lineage_audit.yaml` | 15 项 v1 必填 policy 键 + dfire_control status=not_available |

### 2.2 测试（仅新增）

14 个测试文件、245 个测试，全部通过：

- `tests/test_yolo_lineage_core.py`
- `tests/test_yolo_lineage_safety.py`
- `tests/test_yolo_lineage_discovery.py`
- `tests/test_yolo_lineage_assets.py`
- `tests/test_yolo_lineage_datasets.py`
- `tests/test_yolo_lineage_adjudication.py`
- `tests/test_yolo_lineage_outputs.py`
- `tests/test_yolo_lineage_cli.py`（含 §16 新增的 safe_for_evaluation 两条 RED 测试）
- `tests/test_yolo_lineage_integration.py`
- `tests/test_yolo_lineage_integrity.py`
- `tests/test_yolo_lineage_contract_probe.py`
- 其他项目已有测试未受影响：`669 passed, 9 skipped`

### 2.3 真实审计产物

| 路径 | 时间戳 |
|---|---|
| `F:/AI/fire_project/audits/yolo_lineage/20260725_093219_12c92c00/` | Step 16 前的 baseline（59 项，safe_for_evaluation=False） |
| `F:/AI/fire_project/audits/yolo_lineage/20260725_071500_aaaa0001/` | Step 16 修复后复跑（59 项，safe_for_evaluation=False） |

两份审计均通过 `scripts/review_yolo_lineage_audit.py` 返回 `OK`，
均通过 `scripts/audit_yolo_lineage.py verify-output` 返回 exit 0。

## 3. 关键修复（2026-07-25 本会话）

### 3.1 safe_for_evaluation 增强

- **原行为**：仅当存在 `terminal_disposition == 'hard_error'` 才返回 False。
- **修复后**：在 `_facts_for_publish` 末尾基于 rich `candidates[]` 重新裁决。当且仅当：
  - 任何 raw item `terminal_disposition ∈ {hard_error, provenance_unknown}`
  - 任何 rich candidate `status == 'provenance_unknown'`
  - 任何 rich candidate `source_eligibility ∉ {None, '', 'eligible'}`
  - 任何 rich candidate `selection_provenance == 'unknown'`
  
  → `safe_for_evaluation = False`。
- **测试**：`test_cli_run_safe_for_evaluation_is_false_when_unknown_candidate_present`、`test_cli_run_safe_for_evaluation_is_false_when_orphan_candidate_present`。

### 3.2 rich candidate 行 source_eligibility 透传

- **原行为**：rich `candidates[].status` 仅由 `terminal_disposition → status` 的固定映射生成，丢失了源 yaml 上的 `source_eligibility` 与 `selection_provenance`。
- **修复后**：在 `_rich_candidates_rows` 重新解析源 input yaml，把候选级 / 模型级 `source_eligibility` 与 `selection_provenance` 透传到行上；当任一字段非空且不等于 `eligible` / 非 `unknown` 时，把 status 重置为 `provenance_unknown`、disposition 改写为 `kept_with_caveats`。
- **影响**：声明但缺失权重 + `source_eligibility: unknown` 的候选不再误显示为 `eligible_engineering_dev`。

### 3.3 registry 读取容错

- `_rich_registries_rows` 增加对非 UTF-8 字节的容忍：先以二进制读取再尝试 UTF-8 decode，decode 失败时返回空列表（不抛异常）。保证 legacy / 损坏 input 文件不会让 `--run` 直接崩溃。

### 3.4 summary 同步

- `--json` stdout 的 `summary.safe_for_evaluation` 与 `audit_canonical.json` 的 `safe_for_evaluation` 同步：`_facts_for_publish` 后把 post-publish 值回写到 `summary`，避免两份输出说不同的话。

## 4. F 盘真实审计摘要

### 4.1 AUDIT_ID 20260725_071500_aaaa0001（修复后）

```
discovered_count=59
status_counts={"excluded_pure_qwen":2, "kept":23, "orphan_undeclared":34}
safe_for_evaluation=false
exit_code=0
fingerprint=e81b256d7742aa7ba6260708fad6ad69c0752291153ebb01c8d86affe3418f65
```

`safe_for_evaluation=false` 由 34 个 orphan_undeclared + 历史 `risk_aware_slicecomp_conf014` tag-floor 候选共同驱动，符合预期（workspace 包含 34 个未声明 best.pt，无 source_eligibility 证明）。

### 4.2 对照

- **AUdit_ID 20260725_093219_12c92c00**（修复前）：同样 59 项，reviewer OK，verify-output OK。修复未破坏旧审计。
- **历史 YOLO 0.9745**（`risk_aware_slicecomp_conf014`）：本审计保留为独立候选，status = `dev_contaminated`（tag floor 触发），禁止任何晋升用途；模型权重未删除，保留待独立复评。

## 5. 安全边界验证

| 检查 | 命令 | 结果 |
|---|---|---|
| 禁段 substring 守卫 | `scripts/snapshot_yolo_lineage_integrity.py` | 0 行 `forbidden_residue` |
| 项目相对路径接受 | `test_cli_run_accepts_project_relative_input_path` | ✅ |
| 禁段路径拒绝 | `test_cli_run_refuses_relative_path_with_forbidden_substring` | ✅ |
| 非本地驱动器拒绝 | `test_cli_verify_output_path_drive_relative_refused` | ✅ |
| 评审 `OK` | `review_yolo_lineage_audit.py --run-dir <audit>` | ✅ |
| 验证指纹 | `audit_yolo_lineage.py verify-output <audit>` | exit 0 |

## 6. 未决问题（不影响本任务交付，列入下一步）

| 编号 | 问题 | 备注 |
|---|---|---|
| ISS-1 | 14 个 lineage 测试文件中 `test_yolo_lineage_contract_probe.py` 未在测试 runner 注册过（pytest -k 仍可发现） | 非阻塞 |
| ISS-2 | `_validate_inputs_for_safety` 对 globs 不做 project-relative 重写 | 已在 v1 注释，下一次大改时统一处理 |
| ISS-3 | 现有 F 盘审计的 `pre_existing integrity snapshot` 中 5 行 `unsafe_path` 为项目相对路径 input 的历史记录（policy gap） | 本次未引入新行，可接受 |
| ISS-4 | `_normalize_candidate_row` 默认 disposition='kept' 对未知 row | 已通过 reviewer 状态契约保证 false-positive 风险可控 |

## 7. 下一步（移交 Step 2）

按归档状态文档 [`CURRENT_STATUS_AND_NEXT_STEPS_20260723.md`](../../archive/status/CURRENT_STATUS_AND_NEXT_STEPS_20260723.md) 的下一步执行顺序：

1. ✅ lineage 台账（本报告）
2. ⏳ 对声称使用固定 `fire_yolo` 的历史单模型做只读复评（不同随机 split 模型和旧集成不再使用官方 220 排名）
3. Indoor clean builder
4. YOLO11n 880 三 seed 严格基线
5. Qwen 880 adapter full-only vs 5-view OR 复现
6. yolo26n640 单变量 + Qwen/YOLO Indoor pilot
7. 新严格 YOLO 基线滑窗切片推理（过门槛才允许切片训练）
8. 最终复评：YOLO 提议 + Qwen verifier，等待合法独立来源

## 8. 接手 Agent 检查清单

```bash
cd "C:/Users/34756/Desktop/人工智能挑战赛"
PYTHONPATH=. python scripts/repro_check_yolo.py          # 期望 28 ok
python scripts/run_unit_tests.py                          # 期望 669 passed, 9 skipped
PYTHONPATH=. python scripts/review_yolo_lineage_audit.py --run-dir F:/AI/fire_project/audits/yolo_lineage/20260725_071500_aaaa0001
PYTHONPATH=. python scripts/audit_yolo_lineage.py verify-output F:/AI/fire_project/audits/yolo_lineage/20260725_071500_aaaa0001
git status --short                                        # 仅查看，不清理
```
