# DFire 压力包隔离决定（2026-07-17）

> 关联工具：`scripts/validate_validation_source_intake.py`
> 关联协议：`docs/validation/validation_source_intake_protocol_20260717.md`

## 1. 决定

包 `压力样本审核结果_20260715_v1` **永久隔离**，保留为 **`dfire_archive_quarantined_diagnostic_v1`**，仅作为诊断记录归档，不参与任何训练、模型选择、阈值选择、stress_dev、dev 或 lockbox 评估。

## 2. 已审计事实（任务书 §4 全部 4 条）

### 事实 1 — 500 / 500 条目来源均为 `dfire_archive`

- 审计范围：`压力样本审核结果_20260715_v1` 全部 500 条目；
- 审计方法：逐条 SHA 与原始清单对齐；
- 审计结论：**500 / 500 条目**的 `source_id` 字段均为 `dfire_archive`，无一例外。

### 事实 2 — 图片哈希无错、无重复，但来源规则不合格

- 图片文件 SHA-256 已逐张核对：未见哈希损坏或不一致；
- 图片 SHA 在包内未发现重复；
- **来源规则不合格**：`dfire_archive` 命中本项目默认禁用源清单（见 `validate_validation_source_intake.py` 中 `DEFAULT_BLOCKED_SOURCES`），因此即使哈希本身合规，也不允许进入审核候选包。

### 事实 3 — 包用途永久限定

该包只能保留为 `dfire_archive_quarantined_diagnostic_v1`，**禁止**用于：

- 训练（任何模型 / 任何阶段 / 任何权重）
- 模型选择
- 阈值选择 / 阈值搜索
- stress_dev / dev / lockbox 任何形式的评估

任何上述行为一旦发生，即视为盲集污染（参见 CLAUDE.md §5）。

### 事实 4 — 18 个格式问题仅影响诊断记录

- 人工审核表中共发现 18 个格式问题（如 reviewer 字段缺失、stratum 字段命名不一致等）；
- 这 18 个格式问题仅影响"诊断记录"质量（例如排版、可读性、二次审计效率），**不改变**本隔离决定；
- 这些格式问题不能用作"重新纳入审核"的依据。

## 3. 处置纪律

- **不得**移动、复制、重命名该包内的任何图片文件；
- 该包不得**从隔离目录**移入 `datasets/fire_yolo_*`、`datasets/blind_val_*`、`datasets/stress_blind_*`、`runs/`、`configs/frozen_candidates/` 任何一个目录；
- 隔离目录外的引用必须以"已隔离，禁止使用"的方式声明。

## 4. 与预检工具的衔接

- 任何 `dfire_archive` 命中的样本在 `validate_validation_source_intake.py` 中直接被拒绝（`BLOCKED_SOURCE`），不进入"通过"的语义；
- 该决定是"该工具为什么必须把 `dfire_archive` 列入默认禁用源"的事实依据。

## 5. 复用与扩展纪律

未来若有人提议"重新激活 DFire 中的部分样本"：

1. 必须**新建**一份来源清单（CSV），不得直接复用本隔离包；
2. 该 CSV 中的每个条目必须通过 `validate_validation_source_intake.py`；
3. 任何"绕过"工具 CLI 直接走人工流程的提议都视为盲集纪律违规；
4. 重新激活的样本**不会**进入 `stress_dev` 或 `dev`，只会作为**新的**压力候选，遵守 `docs/validation/independent_validation_protocol.md` 的全流程。

## 6. 责任与追溯

- 本决定不可被单人单方面撤销；
- 撤销须满足：默认禁用源清单变更 + 新一轮项目评审 + 在 `docs/validation/blind_eval_records.md` 中显式记录；
- 任何对本决定的修改必须在 `docs/log/YYYY-MM-DD.md` 中留痕。
