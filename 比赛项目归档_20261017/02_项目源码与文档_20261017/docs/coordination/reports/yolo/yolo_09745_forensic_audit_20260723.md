# YOLO `risk_aware_slicecomp_conf014` 0.9745 取证审计

日期：2026-07-23

## 结论

历史记录中的 F1 `0.9745` 可以从现存逐图预测中精确复算，但不能继续作为独立 dev 泛化指标或新训练的晋升基线。

原因不是权重损坏，也不是成绩抄录错误，而是交叉切分泄漏：候选中的四个加权子模型分别使用不同随机种子的 80/20 切分训练，随后统一在 `fire_yolo`（seed 20260626）的 220 张 val 上评估。该评估池中的 219 张至少出现在一个子模型的训练集中。

## 成绩复算

输入：

- 真值：`data/derived/fire_yolo_val/labels_image.json`
- 预测：`F:/AI/fire_project/runs/submission_factory_val/submission_risk_aware_slicecomp_conf014.json`
- 逐图分数：`F:/AI/fire_project/runs/submission_factory_val/submission_risk_aware_slicecomp_conf014.details.csv`

复算结果：

| N | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 220 | 172 | 8 | 1 | 39 | 0.9556 | 0.9942 | 0.974504 |

因此 `0.9745` 是真实保存过的计算结果，不是文档误写。

## 候选组成

冻结配置：`configs/frozen_candidates/20260709_141221_risk_aware_slicecomp_conf014.yaml`

| 子模型 | 权重 | 训练切分 | 权重 |
|---|---|---|---:|
| seed04 | `yolo11n_img640_seed20260704_lr003` | `fire_yolo_seed20260704` | 0.15 |
| seed31 | `yolo11n_img640_seed20260631_lr003` | `fire_yolo_seed20260631` | 0.60 |
| seed01 | `yolo11n_img640_seed20260701_lr003` | `fire_yolo_seed20260701` | 0.05 |
| seed02 | `yolo11n_img640_seed20260702_lr003` | `fire_yolo_seed20260702` | 0.20 |

另使用 `yolo11n_baseline_seed20260626` 作为 trigger/slice 模型。该模型使用 `fire_yolo` 的 train，与 `fire_yolo` val 物理分离；泄漏发生在上述四个加权子模型。

推理参数为：ensemble threshold `0.14`，trigger 区间 `[0.11, 0.15]`，slice threshold `0.30`，tile `640`，overlap `0.25`。220 张中切片触发 12 张，仅 2 张被提升为正例，因此高分主要来自四模型加权集成。

## 泄漏实证

以 `fire_yolo/images/val` 的 220 张为评估池，逐文件名匹配各子模型训练目录，并对命中项复核 SHA-256：

| 子模型训练切分 | 评估图出现在训练集 | 占比 | 内容哈希不一致 |
|---|---:|---:|---:|
| seed31 | 174 / 220 | 79.1% | 0 |
| seed01 | 177 / 220 | 80.5% | 0 |
| seed02 | 186 / 220 | 84.5% | 0 |
| seed04 | 183 / 220 | 83.2% | 0 |

按每张评估图被多少个加权子模型训练过统计：

| 见过该图的子模型数 | 评估图数 |
|---:|---:|
| 0 | 1 |
| 1 | 3 |
| 2 | 24 |
| 3 | 99 |
| 4 | 93 |

即 `219/220` 张被至少一个子模型见过，`192/220` 张被至少三个子模型见过。该评估无法衡量未见数据泛化性能。

## 资产完整性

运行 `scripts/repro_check_yolo.py` 对登记资产进行只读校验：

- checked: 22
- missing: 0
- SHA-256 mismatch: 0

历史权重、`args.yaml`、数据声明和切分摘要仍然存在。丢失的是原训练环境的完整版本快照，不是现有模型资产。

需要修正 `scripts/yolo_repro_db.py`：当前部分 RUNS 行把 seed31/seed01/seed02 的训练数据错误登记为 `fire_yolo`，但对应 `args.yaml` 明确记录其实际路径为各自的 `fire_yolo_seed*`。当前数据库也未完整登记 seed01/seed02 的 data.yaml 与 split summary。

## 可用的干净参考

`yolo11n_baseline_seed20260626` 仅在 `fire_yolo/train` 训练，并在互斥的 `fire_yolo/val` 上评估。其历史 image-level 结果为：

- threshold: `0.11`（在同一工程 dev 上搜索）
- TP/FP/FN/TN: `163/12/10/35`
- F1: `0.9368`

该结果仍受“同一 dev 搜索阈值”的普通乐观偏差影响，但没有上述跨 split 训练泄漏。它与 Qwen 官方 880 双 seed均值 `0.9333` 接近，也解释了为什么近期合规重训通常只有约 `0.88-0.91`，而无法回到 `0.9745`。

## 后续决策

1. 保留所有历史权重和预测，禁止删除或覆盖。
2. 将 `0.9745` 标记为“交叉切分泄漏的历史结果”，不再用于模型晋升。
3. 当前有效基线改为严格使用固定官方 880 train、220 dev 的单模型或同一 880 train 多 seed 集成；所有集成成员不得在 220 dev 上训练。
4. 修正复现数据库中的实际数据路径，并为所有 seed 数据切分补齐内容指纹。
5. 不再优先考古旧 torch/Ultralytics 环境以追求 `0.9745`；环境复现只能用于研究训练漂移，不能消除评估泄漏。
6. 后续建立新的合法独立评估来源后，再裁决 YOLO、Qwen 和两阶段方案。

