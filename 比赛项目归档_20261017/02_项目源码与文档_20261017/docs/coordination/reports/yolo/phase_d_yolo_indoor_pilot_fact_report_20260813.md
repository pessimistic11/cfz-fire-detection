# Phase D YOLO Indoor v2 pilot 事实报告（2026-08-13）

## 结论

YOLO11n official880 + Indoor v2 单 seed pilot 已完成训练和双域评测，但未通过晋升门槛，分支停止，不运行 seed `20260722/23`，不做比例补救。

官方 220 dev 为 `TP/FP/FN/TN=154/13/19/34`，F1 `0.905882`、Recall `0.890173`。Indoor holdout 872 张为 fire Recall `0.968191`、smoke-only specificity `0.777778`。模型对 Indoor 火焰敏感，但烟雾误报明显，且损害官方域 Recall。

## 数据与训练

| 项目 | 值 |
|---|---|
| 官方训练 | 880（完整覆盖） |
| Indoor fire | 220 |
| Indoor smoke-only | 73 |
| 训练总数 | 1173 |
| Indoor 占比 | 24.9787% |
| 官方 dev | 220 |
| seed | 20260721 |
| 参数 | YOLO11n、imgsz 640、50 epoch、batch 16、optimizer auto、workers 0 |
| train/dev SHA 交集 | 0 |
| selected Indoor/holdout SHA 交集 | 0 |
| train manifest SHA-256 | `faedfe5898d65e3e783fecb388a37e5a0538e1d0f78b5ef6224822ece5a5e48c` |
| best.pt SHA-256 | `fcd76883244d04edb3372c206acdb24db0ec3a259a224f8b2d292dc68c759272` |
| run manifest SHA-256 | `d701698cab6d2472a5d27f4bde077f49dce1b0442d6961aeebd7a37ae835d27e` |

训练 50/50 epoch 正常结束，退出码 0，耗时约 `0.383` 小时。

## 门槛裁决

| 门槛 | 基线/要求 | pilot | 结果 |
|---|---:|---:|---|
| 官方 F1 | 0.920821；最好至少 0.925821 | 0.905882 | 失败 |
| 官方 Recall | 至少 0.902514 | 0.890173 | 失败 |
| 官方 FP | 不超过 13 | 13 | 通过上限 |
| Indoor fire Recall | 至少 0.85 | 0.968191 | 通过 |
| Indoor smoke specificity | 至少 0.85 | 0.777778 | 失败 |

本轮不是“smoke-only 降低 FP、仅轻微损伤 Recall”：FP 没有低于同 seed 基线 11，官方 Recall 明显下降，Indoor smoke specificity 也失败。因此任务书允许的一次比例调整缺少明确方向；继续增减 smoke-only 都是在 dev 上试配比，故停止。

## 产物

- 训练：`F:/AI/fire_project/runs/phase_d_20260813/yolo11n_official880_indoor293_seed20260721`
- 官方 dev 汇总：`F:/AI/fire_project/runs/phase_d_20260813/phase_d_yolo_indoor_pilot_dev_metrics.json`
- Indoor holdout：run 目录内 `indoor_holdout_metrics.json`
- 数据集：`F:/AI/fire_project/datasets/yolo_indoor_pilot_v1_20260813`

## 事实边界

- 该结论只否决当前 YOLO11n、25% Indoor、220/73 配比的固定 pilot。
- 不否决 Indoor 数据用于 Qwen 图像级 mixed pilot。
- 不允许用更多 seed、epoch、更大模型或阈值搜索掩盖本次双域门槛失败。
