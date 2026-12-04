# 独立盲测验证协议 v1

> **生效日期**：2026-07-02
> **维护者**：项目组
> **适用范围**：所有进入正式提交序列的候选评估流程

## 1. 核心原则

任何候选进入正式提交序列，必须**同时**通过三层验证：

| 层 | 路径 | 规模 | 角色 |
|---|---|---:|---|
| `val 220` | `F:/AI/fire_project/datasets/fire_yolo/images/val` | 220 | 历史对照（不再作为唯一晋升依据） |
| `blind_val_v1` | `F:/AI/fire_project/datasets/blind_val_v1/` | ~200 | 独立盲集（含 dev/lockbox 双层） |
| `stress_blind_v1` | `F:/AI/fire_project/datasets/stress_blind_v1/` | ~100 | 危险场景集（暗光/小火/夕阳/灯/烟/反光） |

如果候选仅在 220 val 提升 0.002 F1，但 blind_val_v1 没有同步提升 → **不晋升**。

## 2. 纪律（5 条军规）

### 2.1 盲测数据隔离

- `blind_val_v1` 与 `stress_blind_v1` 的图片**永不**进入 `train.zip` 或 `fire_yolo_*` 任一训练切分
- `blind_val_v1` 与 `stress_blind_v1` 的标签**永不**用于阈值搜索、融合权重搜索或规则网格搜索
- 任何 `docs/`、`scripts/`、`configs/` 改动**不得**引用盲测路径作为训练数据

### 2.2 候选冻结

- 每次正式盲测评估前**必须**先将一份候选快照冻结至 `configs/frozen_candidates/`
- 文件命名：`YYYYMMDD_HHMMSS_<name>.yaml`
- 快照必须包含完整配置（模型路径、阈值、融合权重、切片参数、TTA 设置、评估池）
- 从冻结到评估结束期间**不可**修改候选配置

### 2.3 同一天最多 1 次正式盲评

- 每天对**同一评估池**至多进行 1 次正式盲测评估
- 出现"先跑一次，看结果不对，再跑一次"的循环 — 这是污染
- 例外：锁箱评估必须在开发集评估**之后**进行，并明确独立记入台账

### 2.4 防止规则污染

- 如果**根据**盲集结果调整了阈值/融合权重/触发规则 → 立即标记"已污染"
- 下次使用必须新建 blind split（v2），或更换未污染的子集
- 所有污染记录必须写入 `docs/validation/blind_eval_records.md`

### 2.5 锁箱不可逆使用

- `blind_val_v1_lockbox/` 每次使用后**不可**复原（包括子集复用）
- 单个候选赛前在锁箱上至多评估 3 次
- 锁箱评估后，本候选的所有开发集评估记录必须**归档**

## 3. 双层使用模型

```
blind_val_v1
├── manifest.csv (split=dev|lockbox)
├── images/
└── labels_image.json

dev/        ~70% 张    每周最多 1 次    用于方向判断、模型筛选、参数调试
lockbox/    ~30% 张    赛前最多 3 次    用于最终验证、不可复用
```

切分原则：
- 按 `family` 字段做 GroupKFold（同一来源不切穿）
- 70/30 比例
- 每个 family 内至少 1 张进 lockbox（除非该 family < 4 张）

`stress_blind_v1` 不划分开发集和锁箱（单一数据池），但每次评估仍按 §2.2 至 §2.3 执行。

## 4. 评估流程（标准化）

每次正式盲测评估必须**按顺序**执行：

1. **冻结候选**：`python -m scripts.freeze_candidate.py --candidates configs/candidates_val.yaml --candidate <name> --intended-use <reason>` （或 `--candidates` 指向 Qwen YAML 用 `freeze_qwen_candidate.py`）
2. **跑评估**：`python -m scripts.evaluate_blind_image_level.py --frozen <frozen_yaml> --pool-config configs/validation_sets.yaml --pool <pool_name> --output-dir <out_dir>` → 产出 `report.json` / `report.md` / `per_image_scores.csv`
3. **计算自举置信区间**：`python -m scripts.bootstrap_metric_ci.py --scores-csv <csv>` → 产出 `bootstrap.json`
4. **可选：多候选对比**：`python -m scripts.compare_candidates_blind.py --pool <name> --reports <多个 report.json>`
5. **入档**：用 `scripts/append_blind_eval_record.py` 写入 `docs/validation/blind_eval_records.md`
6. **记录规则改动**：若有，使用 `docs/validation/pollution_log.md`（future）

## 5. 评估指标定义

### 5.1 整体指标

- `f1`: image-level F1 = `2*P*R/(P+R)`
- `precision`: TP / (TP + FP)
- `recall`: TP / (TP + FN)

### 5.2 类别子指标

每个 `labels_image.json` 的 `category` 字段单独计算：
- 必须满足 `n >= min_sample_per_category`（默认 5）才报告
- `fp_rate` = category 内 FP 数 / category 总数

### 5.3 自举置信区间

- 分层自举（按 `label` 分层），`n_resamples=2000`
- 输出 `f1_low`, `f1_high` 在 95% 置信水平

### 5.4 不报告的边界条件

- 整体样本 < `min_total_samples`（默认 30）→ 不发报告
- 单一类别 < `min_sample_per_category` → 不报该类

## 6. 数据集格式

### 6.1 `labels_image.json`

```json
[
  {
    "file_name": "dfire_only_fire_000123.jpg",
    "label": 1,
    "category": "clear_flame",
    "difficulty": "medium",
    "source": "dfire_unused",
    "family": "dfire_only_fire",
    "used_for_training": false,
    "review_status": "accepted",
    "reviewer": "manual_v1",
    "notes": "可选"
  }
]
```

字段约束：
- `used_for_training` 必须恒为 `false`
- `review_status ∈ {accepted, rejected, uncertain}`
- `uncertain` 样本不进入 blind 集

### 6.2 `manifest.csv`

| 列 | 类型 | 说明 |
|---|---|---|
| file_name | str | 图片文件名 |
| label | 0/1 | 真实标签 |
| category | str | 见 §5.2 |
| difficulty | str | easy / medium / hard |
| source | str | 数据来源 |
| family | str | 家族分组（用于 GroupKFold 切分） |
| review_status | str | accepted / rejected |
| split | str | dev / lockbox（仅 blind_val_v1） |

## 7. 候选晋升门槛

一个候选从 `candidate_val` 升级到 `candidate_official` 必须满足**全部**：

| 门槛 | 要求 |
|---|---|
| 220 val | 与相同固定训练/验证隔离协议下的基线配对比较；历史 0.9745 已因交叉切分泄漏失效 |
| blind_val_v1 | F1 ≥ 主力，或差距在 bootstrap 误差内 |
| stress_blind_v1 | 关键类别不显著退化（< 5% F1 下降） |
| 错例结构 | FP/FN 不能集中在高风险类别（smoke_no_flame / clear_background 等） |

只有同时满足 4 门才允许晋升。

## 8. 关联文件

| 用途 | 路径 |
|---|---|
| 评估脚本 | `scripts/evaluate_blind_image_level.py` |
| 自举置信区间 | `scripts/bootstrap_metric_ci.py` |
| 对比 | `scripts/compare_candidates_blind.py` |
| 冻结 | `scripts/freeze_candidate.py` / `scripts/freeze_qwen_candidate.py` |
| 配置格式 | `configs/validation_sets.yaml` |
| 候选冻结目录 | `configs/frozen_candidates/` |
| 评估记录台账 | `docs/validation/blind_eval_records.md` |
| 协议源码 | `scripts/independent_validation_protocol.py` |

## 9. 修订记录

- **v1（2026-07-02）**：首次发布。三层验证体系正式上线。
- **重建备注（2026-07-15）**：项目源码 2026-07-14 18:02 被外部操作清空，本文档按会话记忆 + F 盘运行产物反推重建。protocol 本身（F 盘 `runs/blind_eval/` 里的 report.json 等可佐证）未变。
