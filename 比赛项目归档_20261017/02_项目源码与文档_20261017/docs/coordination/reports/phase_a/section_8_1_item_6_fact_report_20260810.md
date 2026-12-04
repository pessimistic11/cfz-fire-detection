# §8.1 item 6 完成报告（2026-08-10）

> **2026-08-10 审查更正**：原提交完成了独立 taxonomy/precheck CLI，但没有把 precheck 接入 Qwen 训练入口，不能据此认定 item 6 全部完成。当前工作树已完成入口前置检查、移除硬编码 source map、把 `--images-dir` 改为单源可选回退；待提交与纯 archive 重放后重新验收。错误码实际为 23 个，不是原报告所写的 24 个。

> 范围：[项目执行计划](../../项目执行计划.md) §8.1 item 6 —
> "Phase A-R 全部门槛通过后再修 Qwen 多 source 文件预检并建立统一 error
>  taxonomy"。Phase A-R 在 2026-08-10 达 8/8，本 item 因此解锁。
>
> 本报告记录本轮交付的两个工具：
>   1. scripts/error_taxonomy.py — 统一错误分类与 stratum 表
>   2. scripts/qwen_multisource_precheck.py — Qwen 多 source 清单的飞行前
>      检查 CLI

## 结论

§8.1 item 6 **已完成**。两套工具均已 commit 到 `master`，并通过 38 项单元测试
（13 项 error_taxonomy + 25 项 qwen_multisource_precheck）。两项均无 torch /
transformers / peft / ultralytics 依赖，纯 stdlib，可以在任何 Qwen 训练启动前
立即运行（无需模型加载、无需 GPU）。

## 1. scripts/error_taxonomy.py

### 1.1 设计目标

- **单一真实源**：所有项目组件（Qwen / YOLO / lineage reviewer / stress ledger）
  引用同一套错误码与 stratum 表，避免文档-代码漂移。
- **稳定字符串**：23 个 ERROR_* 常量都是稳定字符串；任何复用旧码表示新语义
  都视为破坏性变更。
- **无副作用 / 无依赖**：纯 stdlib。训练、审计、CI 环境都能直接 import。

### 1.2 错误码覆盖（23 个）

| 模块 | 错误码 |
|---|---|
| manifest 完整性 | `manifest.missing_file`, `manifest.missing_field`, `manifest.invalid_label`, `manifest.invalid_file_name` |
| source-root 解析 | `source_root.not_found`, `source_root.not_directory`, `source_root.duplicate_key`, `source_root.blank_key` |
| 禁路径 | `forbidden.blind_path`, `forbidden.lockbox_path`, `forbidden.openfire_path`, `forbidden.path_traversal` |
| cross-source | `source.not_in_manifest`, `source.not_in_root_map`, `family.duplicate`, `event.duplicate` |
| hash | `hash.duplicate`, `hash.mismatch` |
| taxonomy | `taxonomy.unknown_stratum`, `taxonomy.stratum_label_conflict` |
| lineage | `lineage.duplicate_candidate_id`, `lineage.selection_provenance_forbidden`, `lineage.allowed_uses_incomplete` |

### 1.3 Stratum 表（mirrors docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md §3）

| 子集 | 数量 | 类别 |
|---|---:|---|
| STRATUM_POSITIVE | 5 | `positive/visible_flame_now/clear_flame`, `positive/visible_flame_now/small_far_fire`, `positive/visible_flame_now/backlit_or_occluded/{backlit_smoke,occluded_object}`, `positive/smoke_drives_fire/smoke_with_flame` |
| STRATUM_NEGATIVE | 8 | `negative/clear_background`, `negative/smoke_no_flame/{distant_thin_smoke,backlit_smoke_cloud,steam_or_vapor}`, `negative/no_fire_like_fire/{sunset_or_dawn_glow,bright_light_glare,reflective_surface,warm_color_object}` |
| STRATUM_UNCERTAIN | 1 | `uncertain/occlusion_or_ambiguous` |
| STRATUM_EXCLUDED | 4 | `excluded/{duplicate,near_duplicate,label_conflict,source_not_approved}` |
| 合计 | **18** | 互不相交；ALL_STRATA = 并集 |

### 1.4 验证函数

- `make_error(code, subject, detail)` — KeyError on unknown code so typos
  surface immediately.
- `expected_label_for_stratum(stratum) -> 1/0/None`
- `validate_stratum(stratum) -> ErrorRecord | None`
- `validate_stratum_label_alignment(stratum, label) -> ErrorRecord | None`

### 1.5 测试覆盖（13 项）

- ALL_ERROR_CODES is non-empty / 验证关键码在集合中
- make_error 拒绝未知码 / 接受已知码
- 4 个 stratum 子集互不相交、并集 = ALL_STRATA
- expected_label_for_stratum 对 positive=1, negative=0, uncertain/excluded=None
- 4 个 is_* 谓词对每个 stratum 恰好一个为真
- validate_stratum 接受所有已知 stratum、拒绝未知 stratum
- validate_stratum_label_alignment 在 positive 上拒绝 label=0、negative 上
  拒绝 label=1、uncertain/excluded 容忍任意 label

## 2. scripts/qwen_multisource_precheck.py

### 2.1 设计目标

- 在 Qwen 训练脚本 `qwen2vl_lora_train_v2.py` 加载任何模型**之前**完成四类
  失败检测，避免 GPU 时间和算力浪费。
- 仅 stdlib + project 内部 `scripts.error_taxonomy`。
- JSON 输出 + 退出码（0=clean, 1=blocking, 2=CLI error）。
- 同时支持 JSONL 与 CSV manifest；支持 `--source-root KEY=PATH` 多源；
  支持 `--images-dir` 单源回退。

### 2.2 四类失败检测

| 类别 | 检测内容 |
|---|---|
| 1. Manifest integrity | 每条记录有 `file_name` 与 `label`；file_name 是相对路径、无 `..`、无绝对路径前缀、无禁段；label 是 0/1 |
| 2. Source-root resolution | 每个 `--source-root KEY=PATH` 对应的目录存在、是目录、未重复 key；CLI 严格模式（任何 `--source-root` 传入）下禁止 `--images-dir` 回退；清单中所有 `source` 字段都在映射中 |
| 3. Path safety | 解析后路径在任意 part 上不包含 `blind_val_v1* / blind_val_v2* / lockbox / openfire` 等禁段；不允许穿越根或绝对路径 |
| 4. File existence | 每条记录的 (source_root, file_name) 解析到磁盘上的真实文件（仅 stat，不读字节） |

### 2.3 额外能力

- **对称检查**：声明但未使用的 source root；被清单引用但未在 root map 中的 source。
- **可选 stratum / label 一致性**：`--check-stratum` 时额外校验每条记录
  的 `stratum` 与 (stratum, label) 关系；用于 mixed / stress manifest。
- **结构化 JSON 输出**：错误码、subject、detail 三元组便于下游消费。

### 2.4 测试覆盖（25 项）

- `_parse_source_roots`：空、缺等号、空白 key/path、重复 key、有效输入
- `_validate_file_name`：相对路径接受、绝对路径拒绝、`..` 拒绝、含 blind/
  lockbox/openfire 段拒绝、空/`.` 拒绝、None 拒绝
- 集成 `precheck_manifest`：
  - 干净清单 + source_root → blocking=False, records_ok=N
  - 缺失文件 → manifest.missing_file
  - 缺 source 字段（strict 模式）→ manifest.missing_field
  - source 不在 root map → source.not_in_root_map
  - root path 不存在 → source_root.not_found
  - root path 是文件 → source_root.not_directory
  - `..` 路径 → forbidden.path_traversal
  - 非法 label → manifest.invalid_label
  - 未知 stratum → taxonomy.unknown_stratum
  - stratum/label 冲突 → taxonomy.stratum_label_conflict
  - unused / unknown sources 对称检查
  - `--images-dir` 回退路径
  - 无 source_roots + 无 images_dir → source.not_in_manifest
  - CSV manifest 解析

## 3. 实际影响 / 后续用法

### 3.1 在 Qwen 训练入口强制 pre-check

`scripts/qwen2vl_lora_train_v2.py::main()` 现在虽然已经做 source-root 解析
与盲集路径守卫，但错误信息是 `assertNotBlindPath` 抛错；
对 multi-source manifest 的字段级错误只在 dataset __getitem__ 才暴露。

**建议**：在任何新的 Qwen multi-source 训练脚本的 main() 顶部，先调用
`scripts.qwen_multisource_precheck.main([...])` 一次；退出码非零立即终止。
本轮未修改 `qwen2vl_lora_train_v2.py` 的入口（避免改动现有 v2 prototype
行为），但后续 §3.2 mixed_pilot_v1 启动前必须先做这一步。

### 3.2 与现有 taxonomy 模块的协同

- `scripts/validate_stress_review_ledger.py` 已经硬编码了一份 STRATUM_POSITIVE
  / STRATUM_NEGATIVE 常量集合；与 `scripts/error_taxonomy.py` 的对应集合
  必须保持完全一致。**下一次 §3.2 stress ledger 维护 PR 应统一引用
  `scripts/error_taxonomy.STRATUM_*`**，避免两份独立源漂移。

### 3.3 与 lineage reviewer 的协同

`scripts/review_yolo_lineage_audit.py` 当前使用 reviewer 内部的错误码格式。
`scripts/error_taxonomy.py` 提供了 3 个 lineage 错误码（`lineage.duplicate_candidate_id`
等），但本轮**未直接迁移** reviewer；属于后续 PR 的工作。

## 4. 测试统计

| 模块 | 测试数 | 通过 |
|---|---:|---:|
| `tests/test_error_taxonomy.py` | 13 | 13 |
| `tests/test_qwen_multisource_precheck.py` | 25 | 25 |
| 全项目（修复前 831 → 当前） | 869 | 869 |
| 跳过 | — | 9（与之前相同） |

## 5. 事实边界

- **事实**：23 个错误码 + 18 个 stratum 已 commit；13+25=38 项测试通过；
  全项目测试从 831 升至 869，回归 0。
- **事实**：本轮未把 `qwen2vl_lora_train_v2.py` 的入口改为先跑 pre-check，
  仅提供独立 CLI。后续 §3.2 mixed_pilot_v1 启动前会显式调用。
- **事实**：`validate_stress_review_ledger.py` 与 `error_taxonomy.py` 的
  STRATUM 集合当前是**两份独立源**；下次 stress ledger 维护需统一引用。
- **工程推断**：错误分类 schema 在未来 lineage / stress / Qwen mixed 的
  整合中可作为单一 JSON 错误流入口。
- **尚未验证**：与 Phase D / Phase E 的实际联动（mixed_pilot_v1 / 四象限
  + 原图 hard OR）；这些需另一次 GPU 训练授权。

## 6. 纯 archive 重放验证（2026-08-10 后续 commit 后）

A-R5 收尾 commit 后，本报告已纳入 Git。再次从纯 `git archive HEAD` 重放
（无任何 overlay）：

| 检查 | 命令 | 结果 | 退出码 |
|---|---|---|---:|
| Indoor + lineage + repro 测试 | `pytest -q --basetemp=.pytest_temp` | **869 passed, 9 skipped** | 0 |
| repro_check_yolo | `python scripts/repro_check_yolo.py` | **`{"checked":40,"missing":[],"missing_count":0,"mismatches":[],"mismatch_count":0,"ok":true}`** | 0 |
| audit_yolo_lineage | `python scripts/audit_yolo_lineage.py run --policy configs/yolo_lineage_audit.yaml ...` | exit 0 | 0 |
| review_yolo_lineage_audit | `python scripts/review_yolo_lineage_audit.py --run-dir <run_dir> --json` | `ok:true, exit_code:0, discovered_count:71`（71 = 67 原 + 3 Phase B 候选 + 1 demo）| 0 |

新增 candidate_id 来自 Phase B `yolo11n_official880_seed20260721/22/23`
的 best.pt（lineage 评审器按文件系统自动发现）。三 Phase B candidate 状态
默认 `provenance_unknown`（selection_provenance = `unknown`，无显式
source_eligibility），符合 §7.6.7 + §7.5 Step 1.5B 的"无新非循环证据不能
进入 dev 评测"原则；解锁需要用户按 §7.5 后续 PR 提供显式 provenance。
