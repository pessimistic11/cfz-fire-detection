# Phase C YOLO11n 896 单变量试验事实报告（2026-08-10）

## 结论

本次完成 YOLO11n seed `20260721` 的 896 分辨率单变量试验。训练与正式推理均使用 896，其余参数和官方 `880/220` 数据成员保持不变。

正式 220 dev 结果为 `TP/FP/FN/TN=160/8/13/39`，Precision `0.952381`，Recall `0.924855`，F1 `0.938416`。整体 F1 与 FP 门槛通过，但最小框 Recall 仅提升 `0.012658`，未达到预注册 `+0.05` 门槛。因此保留该权重和证据，但不补 seed `20260722/23`，也不晋升为稳定主模型。

## 冻结配置

| 项目 | 值 |
|---|---|
| run | `yolo11n_img896_seed20260721` |
| train/dev | 官方固定 `880/220`，SHA-256 交集 0 |
| seed | `20260721` |
| 参数 | imgsz 896、50 epoch、batch 16、optimizer auto、lr0 0.01、mosaic 1.0、close_mosaic 10、mixup 0、workers 0 |
| 评估 | imgsz 896、阈值 `0.11`、完整 220 dev |
| data.yaml SHA-256 | `58705dcb9020a9ee6fd928747153c5b8d8bdc52947eb762e38df66f27cb10c6c` |
| 初始模型 SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| best.pt SHA-256 | `9d81ba1dba68daeba073955965b77c2538d1479704ea33f6d97a40fae754658f` |
| run manifest SHA-256 | `fa27781b1cb745670e0708e4f6747bb273e15ae9dc8c3d024b920b26141cb3e8` |

训练耗时约 `0.536` 小时，训练显存约 `4.22 GiB`。输出目录为 `F:/AI/fire_project/runs/phase_c_20260810/yolo11n_img896_seed20260721`。

## 与同 seed 640 对照

| 指标 | YOLO11n 640 | YOLO11n 896 | 变化 | 门槛 |
|---|---:|---:|---:|---:|
| F1 | 0.920821 | 0.938416 | +0.017595 | 至少 +0.005，通过 |
| FP | 11 | 8 | -3 | 不增加超过 2，通过 |
| Recall | 0.907514 | 0.924855 | +0.017341 | 诊断 |
| 最小框 Recall (`area <= 0.001`) | 0.886076 | 0.898734 | +0.012658 | 至少 +0.05，未通过 |
| 中框 Recall (`0.001 < area <= 0.005`) | 0.901961 | 0.921569 | +0.019608 | 诊断 |
| 大框 Recall (`area > 0.005`) | 0.953488 | 0.976744 | +0.023256 | 诊断 |

896 单 seed 的 paired-image bootstrap 95% F1 CI 为 `0.911243-0.962099`。该区间是单模型逐图重采样的不确定性，不是多 seed 稳定性证据。

## 产物完整性

- 训练完成 50/50 epoch，退出码为 0。
- `run_manifest.json`、`train_complete.json`、`args.yaml`、`results.csv`、`weights/best.pt` 和 `weights/last.pt` 均存在。
- 正式评估使用全新 `predict_dev_full220_v2`，覆盖 220 张 dev。
- `evaluation_manifest_full220_v2.json` 明确记录 `inference_imgsz=896`。
- 汇总文件为 `F:/AI/fire_project/runs/phase_c_20260810/phase_c_yolo11n_img896_dev_metrics.json`。

## 后续决策

1. 不运行本分支 seed `20260722/23`。
2. 该权重保留为工程候选，可在最终错误交集分析中参考，但不能以单 seed F1 晋升。
3. Phase C 下一项只能按任务书评估固定三 seed 等权 ensemble 或水平翻转 TTA；不得同时改变训练数据、架构或阈值。
4. Indoor 外部数据仍属于 Phase D，必须单独解释。
