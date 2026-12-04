# 压力样本人工审核台账规范（v1，2026-07-16）

> 配套脚本：`scripts/validate_stress_review_ledger.py`
> 配套测试：`tests/test_validate_stress_review_ledger.py`
> 权威引用：`docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md` §3-§5
>            `docs/validation/independent_validation_protocol.md` §6
>            `docs/validation/BLIND_VAL_V2_BUILD_PROTOCOL.md` §1-§5

本规范定义**审核完成**后必须落盘的台账（区别于 `scripts/validate_stress_review_queue.py` 处理的"审核队列"——后者允许 `review_status=pending`）。

## 1. 适用场景

仅用于 `stress_blind_v1`（dev / lockbox / stress_dev_v1）的样本审核结果回收。**不**用于：

- 训练数据（`fire_yolo`、`fire_yolo_hardneg_*`、`qwen_pilot_100_seed20260715`）——台账不记录这些；
- `blind_val_v2` 的审核台账——后者由 `docs/validation/BLIND_VAL_V2_BUILD_PROTOCOL.md` 与 `scripts/build_blind_val_v2.py` 共同约束，不在本文档范围。

## 2. 编码与文件格式

- 文件扩展名：`.csv`；
- 字符编码：UTF-8（允许 UTF-8 BOM）；
- 行尾：LF 或 CRLF 都接受；
- 第一行必须是表头，列名严格匹配下表（大小写敏感）。

## 3. 字段定义

| 字段 | 类型 | 必填 | 含义 |
|---|---|---|---|
| `sample_id` | str（≤128） | ✅ | 审核批次内唯一主键 |
| `candidate_path` | str（≤1024） | ✅ | 候选图像的**本地**绝对路径；不强制要求文件存在，但路径前缀将用于门禁 7 |
| `sha256` | str（64 hex） | ✅ | 候选图像的 SHA256（小写） |
| `source_id` | str | ✅ | 来源 ID，必须与 `configs/DATA_SOURCE_REGISTRY.yaml` 一致 |
| `family_id` | str | ✅ | 同来源的事件族 ID（视频同场景、连续帧归一族） |
| `event_id` | str | ✅ | 单次事件 ID；`family_id + event_id` 是切分最小单位 |
| `proposed_split` | enum: `dev` / `lockbox` / `stress_dev_v1` | ✅ | 拟进入的 split |
| `stratum` | enum（见 §4） | ✅ | 分类树路径，必须与 `proposed_label` 一致 |
| `proposed_label` | `0` / `1` | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填 0/1；UNCERTAIN/EXCLUDED 行允许空 |
| `reviewer_1` | str | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填；UNCERTAIN/EXCLUDED 行允许空 |
| `reviewer_1_label` | `0` / `1` | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填 0/1；UNCERTAIN/EXCLUDED 行允许空 |
| `reviewer_2` | str | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填；UNCERTAIN/EXCLUDED 行允许空 |
| `reviewer_2_label` | `0` / `1` | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填 0/1；UNCERTAIN/EXCLUDED 行允许空 |
| `consensus_label` | `0` / `1` | 视 stratum 而定（见 §5） | POSITIVE/NEGATIVE 行必填 0/1 且必须等于 reviewer_*_label；UNCERTAIN/EXCLUDED 行允许空 |
| `consensus_reason` | str（≤2048） | ✅ | 全部行必填；如出现 §4.2 的"颜色与上下文打架"必须以多数票解决并写明 |
| `review_status` | `accepted` / `rejected` / `uncertain` | ✅ | 见 §5 |
| `exclusion_reason` | str（≤2048） | UNCERTAIN/EXCLUDED 行必填；rejected 时必填 | 拒绝原因 |

## 4. stratum 枚举（与 taxonomy §3 对齐）

### 4.1 正样本

- `positive/visible_flame_now/clear_flame`
- `positive/visible_flame_now/small_far_fire`
- `positive/visible_flame_now/backlit_or_occluded/backlit_smoke`
- `positive/visible_flame_now/backlit_or_occluded/occluded_object`
- `positive/smoke_drives_fire/smoke_with_flame`

### 4.2 无火负样本

- `negative/clear_background`
- `negative/smoke_no_flame/distant_thin_smoke`
- `negative/smoke_no_flame/backlit_smoke_cloud`
- `negative/smoke_no_flame/steam_or_vapor`
- `negative/no_fire_like_fire/sunset_or_dawn_glow`
- `negative/no_fire_like_fire/bright_light_glare`
- `negative/no_fire_like_fire/reflective_surface`
- `negative/no_fire_like_fire/warm_color_object`

### 4.3 不确定 / 排除（不可进评估）

- `uncertain/occlusion_or_ambiguous`
- `excluded/duplicate`
- `excluded/near_duplicate`
- `excluded/label_conflict`
- `excluded/source_not_approved`

落入 4.3 的样本 `review_status` 必须为 `rejected`；保留台账仅作审计追溯。

## 5. review_status 语义

| 值 | 含义 | 是否可进评估 |
|---|---|---|
| `accepted` | 双审一致、共识达成；仅允许 POSITIVE/NEGATIVE 行 | ✅（前提：split 与 stratum 通过门禁） |
| `rejected` | 拒绝进评估；UNCERTAIN/EXCLUDED 行**必须**为此值 | ❌ |
| `uncertain` | 审核未完成或冲突未解 | ❌ |

### 5.1 UNCERTAIN / EXCLUDED 行的字段差异（任务书 R6 推荐方案）

| 字段 | POSITIVE/NEGATIVE 行 | UNCERTAIN/EXCLUDED 行 |
|---|---|---|
| `proposed_label` | 必填 `0`/`1` | 允许空 |
| `reviewer_1` / `reviewer_2` | 必填、必须不同 | 允许空 |
| `reviewer_1_label` / `reviewer_2_label` | 必填 `0`/`1`、必须一致才能 `accepted` | 允许空 |
| `consensus_label` | 必填 `0`/`1`、必须等于 reviewer 一致值 | 允许空 |
| `consensus_reason` | 必填 | **必填** |
| `review_status` | `accepted` 或 `rejected` | **必须** `rejected` |
| `exclusion_reason` | rejected 时必填 | **必填** |

UNCERTAIN/EXCLUDED 行不计入 `accepted_rows`，也不得进入评估（任务书 R6）。

## 6. 门禁清单（与脚本 `validate_ledger` 函数一一对应）

| # | 门禁 | 失败响应 |
|---|---|---|
| 1 | 缺字段、空主键、重复 `sample_id`、重复 SHA256 | 整行 block |
| 2 | 非法标签、非法 `review_status`、正/负标签与 stratum 矛盾 | 整行 block |
| 3 | 两名审核人缺失、相同、双人标签不一致却标 `accepted` | 整行 block |
| 4 | `uncertain` / 排除 / 无共识样本被标为可进入评估 | 整行 block |
| 5 | 同一 `family_id+event_id` 跨多个 split | 全表级 block |
| 6 | 拟进入 dev 的样本带 lockbox 路径痕迹（`blind_val_v1_lockbox`、`blind_val_v2_lockbox`、`/private/`、`/lockbox/`） | 整行 block |
| 7 | 已知禁用来源或缺失 `source_id/family_id/event_id` | 整行 block |
| 8 | CSV 编码不可读（非 UTF-8 / 非 UTF-8 BOM） | 退出码 2，stderr 输出 `LEDGER_FORMAT_ERROR` |

## 7. 已知禁用来源（默认白名单）

```text
official_competition_train    # 官方训练集及其派生
dfire_archive                 # F:/AI/archive/data 已用于训练 / 旧盲测
blind_val_v1 / blind_val_v1_dev / blind_val_v1_lockbox
blind_val_v1_stress_dev_v1
q1_train_manifest             # qwen_pilot_100_seed20260715 已用于训练
```

可用 `--banned-source-id` **追加**更多禁用源（可多次）；**不**可减少内置默认（任务书 R5），CLI 永远是 `BANNED_SOURCE_IDS ∪ 用户集合`。

## 8. CLI 调用

```powershell
python -m scripts.validate_stress_review_ledger --ledger docs/validation/stress_review_ledger_template.csv
```

退出码：

- `0`：台账通过全部门禁；
- `1`：至少一个 blocking 错误；
- `2`：编码 / 文件格式错误。

JSON 摘要输出到 stdout（含 `valid`、`blocking_errors`、`accepted_rows`、`stratum_counts`、`label_counts`、`review_status_counts`、`split_counts`、`consensus_agree`、`consensus_disagree`、`double_review_rate`、`errors`）。**不**写入任何数据目录。

## 9. 修订记录

- **v1（2026-07-16）**：首次发布；与 `docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md` §3-§5 对齐；与 `docs/validation/independent_validation_protocol.md` §6 对齐。
- **v1.1（2026-07-16，返工）**：
  - R5：默认禁用源不可被 CLI 清空；CLI 永远是 `BANNED_SOURCE_IDS ∪ 用户集合`。
  - R6：UNCERTAIN/EXCLUDED 行的 `proposed_label` / 双审字段 / `consensus_label` 允许为空（任务书 R6 推荐方案），但 `consensus_reason` 与 `exclusion_reason` 必填；`review_status` 必须 `rejected`；统一规范、模板、测试与实现。
