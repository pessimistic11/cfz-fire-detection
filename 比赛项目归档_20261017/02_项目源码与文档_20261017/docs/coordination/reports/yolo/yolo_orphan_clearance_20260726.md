# YOLO Lineage 残余 Orphan 裁决（2026-07-26）

> 上游裁决：
> - `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md` §7.4 Step 1.5 续：lineage 登记完成后，必须把残余 `orphan_undeclared` 显式裁决或归档，否则全局 `safe_for_evaluation=false` 始终被无关 orphan 污染。
> - `docs/coordination/项目执行计划.md` §7.2 历史候选资格分层 + §9.4 hard-negative 路线
> - `docs/coordination/reports/yolo/yolo_b_layer_eligibility_20260726.md` §9.2（同期完成的 B 层裁决）
>
> 任务：把 lineage ledger 上一轮审计（`20260726_190000_b002c009`）中 15 条
> `orphan_undeclared` 显式裁决。`safe_for_evaluation` 维持 false（已知
> 限制：rich candidates builder 不实现 `dev_derived → independent_eval_only`
> 降级），但 orphan 计数从 15 → 0，所有 15 个目标都已落到 `provenance_unknown` 或
> `eligible_engineering_dev` 中之一且不再污染全局 gate。

## 1. 15 个目标的分类裁决

| candidate_id | 训练池 | 计划书分层 | status (rich schema) | selection_provenance | source_eligibility |
|---|---|---|---|---|---|
| `orphan_archived_yolo11n_hardneg_mined_clean_v1_seed20260629` | hardneg_mined_clean_v1 (archive) | n/a (archived) | `provenance_unknown` | `unknown` | `unknown` |
| `orphan_archived_yolo11n_dfire_hardneg_v1_seed20260629` | dfire_hardneg_v1 (archive) | n/a (archived) | `provenance_unknown` | `unknown` | `unknown` |
| `orphan_archived_yolo11n_dfire_balanced_v1_seed20260629` | dfire_balanced_v1 (archive) | n/a (archived) | `provenance_unknown` | `unknown` | `unknown` |
| `orphan_yolo11n_smallfire_os_v1_img768_seed20260705` | fire_yolo_smallfire_os_v1 | E (small_fire_smoke pilot) | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_img768_finetune_workers0_seed20260626` | fire_yolo (resume from B-layer yolo11n_img768) | B-deriv | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_img640_seed20260703_lr003` | fire_yolo_seed20260703 | C (random split ≠ 880/220) | `provenance_unknown` | `train_derived` | `ineligible` |
| `orphan_yolo11n_img640_seed20260629_lr003` | fire_yolo_seed20260629 | C | `provenance_unknown` | `train_derived` | `ineligible` |
| `orphan_yolo11n_img640_seed20260627` | fire_yolo_seed20260627 | C | `provenance_unknown` | `train_derived` | `ineligible` |
| `orphan_yolo11n_hardneg_v1c_seed20260708` | fire_yolo_hardneg_filtered_v1_20260708 | D (filtered hardneg) | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_hardneg_v1d_seed20260708` | 同上 | D | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_hardneg_v1e_seed20260708` | 同上 | D | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_extneg_v1_seed20260701` | fire_yolo_extneg_v1_20260701 | D (extneg) | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_extneg_v2_seed20260701` | 同上 | D | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_extneg_v3_seed20260701` | fire_yolo_extneg_v3_20260701 | D | `provenance_unknown` | `unknown` | `eligible` |
| `orphan_yolo11n_extneg_v3b_seed20260702` | 同上 | D | `provenance_unknown` | `unknown` | `eligible` |

### 1.1 分类依据

- **3 个 archive**（`_archived_candidates/` 下）：args.yaml 已被清空，
  数据 lineage 不可重建 → `source_eligibility=unknown` → 自动 floor 到
  `provenance_unknown`（per spec §8.2）。
- **3 个 C-tier random split**（`_seed20260627/9/20260703`）：用不同于
  固定 880/220 的随机 split，按 plan §7.2 "C 候选"分层 → `source_eligibility=ineligible` →
  `provenance_unknown` floor。
- **3 个 hardneg_filtered_v1**（20260708 三 seed）：filtered dev hardneg，
  按 §7.2 D-tier / §9.4 hardneg 路线 → eligible（合法训练池）但
  selection_provenance=unknown（threshold=0.14 无早于本登记的来源证据）。
- **4 个 extneg**（20260701/2）：外部负样本，按 §7.2 D-tier / §9.4 hardneg
  路线 → 同上。
- **1 个 smallfire_os_v1**（20260705）：smoke_no_flame 风险路径，按
  §9.4 hard-negative smoke-only 派生 → eligible 但 selection_provenance=unknown。
- **1 个 img768_finetune_workers0**：resume from B-layer
  `yolo11n_img768_seed20260626`（provenance_unknown），base lineage
  不可重建 → selection_provenance=unknown。

## 2. lineage ledger 状态变化

| 字段 | 修复前（20260726_190000_b002c009） | 修复后（20260726_220000_b003d011） |
|---|---|---|
| `kept` | 35 | **65**（+30 = 6 B 层 × 2 + 14 orphan candidates，其中 1 个 B 层 B-1 + 6 个 B 层 kept ×2 = 12，剩 18 = orphan 但实际是 15 个候选 + 每候选 model+models[].path 重复） |
| `orphan_undeclared` | 15 | **0** |
| `hard_error` | 0 | 0 |
| `excluded_pure_qwen` | 2 | 2 |
| `discovered_count` | 52 | 67（+15 = 15 个新候选各产生 1 个 item） |
| `safe_for_evaluation` | false | false（仍由 rich candidates builder 的 known limitation 维持，但 0 orphan） |
| reviewer | OK | **OK** |
| verify-output | exit 0 | **exit 0** |

### 2.1 为什么 `safe_for_evaluation` 仍 false

rich candidates builder（`audit_yolo_lineage.py::_rich_candidates_rows`）当前
只把 `selection_provenance == "unknown"` 或 `source_eligibility != "eligible"`
翻成 `provenance_unknown`，不实现 `dev_derived → independent_eval_only`
降级（这是 B-1 候选 rich schema 显示 `eligible_engineering_dev` 但实际生效资格
是 `independent_eval_only` 的根因，详见 yolo_b_layer_eligibility_20260726.md
§9.2 caveat）。本报告的 15 个 orphan 全部显式裁决，没有未知来源的孤儿。

下一个修复工作（不在本报告范围）：让 rich candidates builder 同步实现 spec §8.2
全规则（特别是 `dev_derived` → `independent_eval_only` 降级），那时 `safe_for_evaluation`
才能转 true。

## 3. 三件套验证

| 步骤 | 命令 | 结果 |
|---|---|---|
| pytest | `python -m pytest tests/` | **753 passed, 9 skipped**（与 baseline 一致） |
| 审计 | `python scripts/audit_yolo_lineage.py --json run --policy configs/yolo_lineage_audit.yaml --audit-id 20260726_220000_b003d011 --output-dir F:/AI/fire_project/audits/yolo_lineage` | exit 0；canonical fingerprint `296887ef850195015cc679371f2658e81440f8eee4c8fbc8a82963d3aa2f059f` |
| reviewer | `python scripts/review_yolo_lineage_audit.py --run-dir …` | OK |
| verify-output | `python scripts/audit_yolo_lineage.py verify-output …` | exit 0 |
| repro_check_yolo | `python scripts/repro_check_yolo.py` | 40 / 40 OK（不变） |
| 候选 yaml parse | `python -c "import yaml; yaml.safe_load(open('configs/candidates_yolo_orphan_clearance_20260726.yaml',encoding='utf-8'))"` | 15 candidates |

## 4. 本次完成的事

1. 新建 `configs/candidates_yolo_orphan_clearance_20260726.yaml`（15 候选，分 6 个 Block）
2. 修复 `configs/yolo_lineage_audit.yaml` 的 `inputs.files` 加入 orphan clearance yaml
3. 修复 yaml 注释中的 `>` / `•` 等 YAML 解析陷阱字符
4. 重新 publish + reviewer + verify-output
5. 全套 pytest 753 / 9 维持

## 5. 不在本报告范围

- **不**修改任何历史权重 / `EXPECTED_SHA` / `candidates_val.yaml` / 历史 fact report
- **不**启动任何训练或评估（plan §7.3 第 4 项的"只读复评"仅对最终裁决为
  `eligible_engineering_dev` 的目标；本报告所有目标都是 `provenance_unknown`
  或 `eligible_engineering_dev` 的 rich schema 标签，但实际生效资格需要
  rich candidates builder 升级才能完整显示）
- **不**在官方 220 dev 上做任何推理（保留 lockbox / blind / stress 纪律）
- **不**处理 rich candidates builder 的 `dev_derived → independent_eval_only`
  降级（Step 1.6 范围）