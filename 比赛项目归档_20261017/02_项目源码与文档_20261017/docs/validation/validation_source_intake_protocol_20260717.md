# 验证候选来源预检工具使用协议（2026-07-17）

> 工具脚本：`scripts/validate_validation_source_intake.py`
> 测试：`tests/test_validate_validation_source_intake.py`
> CSV 模板：`docs/validation/validation_source_intake_template.csv`
> 关联隔离决定：`docs/validation/dfire_pressure_package_quarantine_decision_20260717.md`

## 1. 工具定位

`validate_validation_source_intake.py` 是一个**来源级预检 CLI**，位于压力集入审前的最外层门禁。

它**只做**以下三件事：

1. 读取一份候选清单 CSV，逐行核对元数据是否齐全、合规、可追溯；
2. 对每行命中拒绝条件时，给出**机器可读**的 JSON 摘要（带 sample_id 与原因码）；
3. 默认禁用源始终生效；CLI `--extra-blocked-source` 只能追加，不可删除默认。

它**不做**：

- 不读取、不复制、不重命名、不移动任何图片；
- 不下载外部数据；
- 不构建 dev / lockbox；
- **不**等同于"准入 dev / lockbox"。通过 = 该条目可进入"人工审核候选包"，不等于准许任何评测使用。

## 2. CSV 字段最小集（按任务书 §3 顺序）

```
sample_id, sha256, candidate_path, source_id, source_url,
license_status, license_evidence_url, permitted_internal_evaluation,
family_id, event_id, collection_date, proposed_use,
review_package_status, exclusion_status, notes
```

字段顺序可与 CSV 实际列顺序不同，但每列必须存在；缺少任一必需字段 → 退出码 2。

## 3. 拒绝条件（命中任一即整行拒绝）

| # | 条件 | 拒绝原因码 |
|---|---|---|
| 1 | `source_id` 命中默认/追加禁用源（默认：`dfire_archive` / `official_competition_train` / `blind_val_v1`） | `BLOCKED_SOURCE` |
| 2 | `source_id` / `family_id` / `event_id` 任一缺失或为 `unknown` / `n-a` | `MISSING_OR_UNKNOWN_ID` |
| 3 | `license_status` 不是 `confirmed`，或 `permitted_internal_evaluation` 不是 `true` | `LICENSE_NOT_CONFIRMED` / `INTERNAL_EVAL_NOT_PERMITTED` |
| 4 | `license_evidence_url` 缺失或为空 | `LICENSE_EVIDENCE_URL_MISSING` |
| 5 | `proposed_use` 不是 `stress_dev_candidate` | `PROPOSED_USE_NOT_STRESS_DEV_CANDIDATE` |
| 6 | `review_package_status` 不是 `not_yet_reviewed` | `REVIEW_PACKAGE_STATUS_NOT_PENDING` |
| 7 | SHA 重复 / sample_id 重复 / 同一 sample_id 跨多行 family 或 event 矛盾 | `DUPLICATE_SHA256` / `DUPLICATE_SAMPLE_ID` / `SAMPLE_FAMILY_EVENT_MISMATCH` |
| 8 | `exclusion_status` 不是 `clear` | `EXCLUSION_STATUS_NOT_CLEAR` |

> 补充硬要求（最小完整性）：`sha256` / `sample_id` / `collection_date` / `candidate_path` 任一为空也拒绝。

## 4. CLI 接口

```powershell
tmp\pytest_venv\Scripts\python.exe scripts\validate_validation_source_intake.py ^
  --csv docs\validation\validation_source_intake_template.csv ^
  --output tmp\intake_summary.json ^
  --extra-blocked-source some_other_blocked_source
```

- `--csv PATH`（必需）：输入 CSV 路径
- `--output PATH`（可选）：JSON 摘要写入路径；省略则输出到 stdout
- `--extra-blocked-source ID`（可重复、可选）：**只能追加**额外禁用源；默认禁用源不可被 CLI 清空（无 `--clear-default-blocked` 之类的参数；本版本根本不接受任何能修改默认清单的 CLI）

## 5. 退出码语义

| 退出码 | 含义 |
|---|---|
| 0 | 全部通过（passed_rows == total_rows，且 block_reasons 为空） |
| 1 | 任一行命中拒绝条件（阻断） |
| 2 | CSV 加载失败（CSV 不存在 / 必需字段缺失 / IO 错误） |

> 当退出码 = 0 时，依然不能直接"准入 dev / lockbox"。该工具只证明来源元数据齐全、可追溯。

## 6. JSON 摘要字段（确定性输出）

`sort_keys=True` + `ensure_ascii=False`：

- `tool_version`
- `generated_at_utc`
- `total_rows` / `passed_rows` / `blocked_rows`
- `block_reasons`（数组，每条含 `row` / `sample_id` / `reason` / `detail`）
- `blocked_sources_seen`（出现过的禁用源）
- `default_blocked_sources`（始终包含 `dfire_archive` / `official_competition_train` / `blind_val_v1`）
- `extra_blocked_sources_cli`（CLI 追加禁用源）
- `effective_blocked_sources`（默认 + 追加的并集）
- `disclaimer`（固定文案："通过 ≠ 准 dev/lockbox，必须经过人工双审与正式评审流程。"）

## 7. 何时阻断

下列任何一种情况**必须**阻断：

1. `source_id` 命中默认禁用清单（即使该行其它字段都正确）；
2. 同一 sample_id 在 CSV 内跨多行出现且 family 或 event 不一致；
3. `permitted_internal_evaluation` 不是 `true`；
4. 任何 `license_evidence_url` 为空；
5. 任何 `exclusion_status` 不是 `clear`。

阻断方式：退出码 1 + JSON 摘要中可见的 `block_reasons` 条目。

## 8. 补丁链路（清楚区分"入审候选包"与"准 dev/lockbox"）

```
[外部数据源 / 历史候选样本]
        │
        ▼
[来源预检 CLI]   ←  本工具，退出码 0/1/2
        │
        ▼
[人工审核候选包（双审）]   ←  通过 ≠ 准入
        │
        ▼
[正式评审 / 冻结 / 进入 dev 或 lockbox 评估]
```

- 本工具只对应第一道关 → 第二道关：仅证明该条目**可被打包**交给人工双审；
- dev / lockbox 的准入必须由人工双审 + 后续评审流程（`docs/validation/independent_validation_protocol.md`、`docs/validation/stress_review_ledger_spec_20260716.md` 等）显式确认；
- 任何 `dfire_archive` 命中的条目必须**直接拒绝**，不要尝试"修补后通过"。详见 `dfire_pressure_package_quarantine_decision_20260717.md`。

## 9. 与其他纪律的衔接

- 与 §0 盲集纪律（CLAUDE.md）：默认禁用 `blind_val_v1`、`official_competition_train`、`dfire_archive` 三项，与项目硬约束一致；
- 与 §1 三层验证体系（CLAUDE.md）：本工具不替代 `validation_sets.yaml`、不替代 `validation_exclusion_index`；仅作为"压力集入审前"的来源级门禁；
- 与 `dfire_pressure_package_quarantine_decision_20260717.md`：DFire 隔离决定是该工具的**前置事实依据**——`dfire_archive` 永不允许进入审核候选包。

## 10. 复验命令

```powershell
tmp\pytest_venv\Scripts\python.exe -m pytest tests\test_validate_validation_source_intake.py -q --basetemp=tmp\pytest_ascii\bt
```

> 沙箱无 pytest venv 实际执行时，按上述命令在本机 PowerShell 复验。
