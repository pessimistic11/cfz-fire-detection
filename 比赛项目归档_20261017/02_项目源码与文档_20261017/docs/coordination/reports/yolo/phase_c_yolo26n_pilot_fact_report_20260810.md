# Phase C YOLO26n 单变量试验事实报告（2026-08-10）

## 结论

本次在用户明确授权本地 RTX 4060 后，完成 `yolo26n640` seed `20260721` 的 50 epoch 单变量架构试验及完整 220 张 dev 正式评估。

结果为 `TP/FP/FN/TN=156/10/17/37`，Precision `0.939759`，Recall `0.901734`，F1 `0.920354`。FP 门槛通过，但 F1 未达到训练前冻结的晋升门槛 `0.930821`，因此 Phase C 架构分支停止，不补 seed `20260722/23`。

## 冻结配置

| 项目 | 值 |
|---|---|
| run | `yolo26n_img640_seed20260721` |
| train/dev | 官方固定 `880/220` |
| seed | `20260721` |
| 参数 | imgsz 640、50 epoch、batch 16、optimizer auto、lr0 0.01、mosaic 1.0、close_mosaic 10、mixup 0、workers 0 |
| 评估阈值 | `0.11` |
| data.yaml SHA-256 | `58705dcb9020a9ee6fd928747153c5b8d8bdc52947eb762e38df66f27cb10c6c` |
| 初始模型 SHA-256 | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| best.pt SHA-256 | `2baed6139b9566062c5873a584fd58d26913065ef31da242b1036f971164db90` |
| run manifest SHA-256 | `ad635be53f506a7b988cff575d461c91f14f2e704bbd8a37cac95bf29a7ec8f0` |

训练输出：`F:/AI/fire_project/runs/phase_c_20260810/yolo26n_img640_seed20260721`。

## 正式指标与门槛

| 候选 | TP/FP/FN/TN | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Phase B YOLO11n 同 seed 基线 | 157/11/16/36 | 0.934524 | 0.907514 | 0.920821 |
| Phase C YOLO26n | 156/10/17/37 | 0.939759 | 0.901734 | 0.920354 |

预注册门槛为 F1 至少达到 `0.930821`，且 FP 不超过 `13`。YOLO26n 的 FP 为 `10`，但 F1 比同 seed 基线低 `0.000467`，距离晋升门槛低 `0.010467`，故不得用额外 seed、更多 epoch或混入外部数据挽救该分支。

## 产物完整性

- 训练正常完成，退出码为 0，`train_complete.json` 已生成。
- `run_manifest.json`、`args.yaml`、`results.csv`、`weights/best.pt` 和 `weights/last.pt` 均存在。
- 正式评估使用全新 `predict_dev_full220_v2`，覆盖固定 220 张 dev。
- `evaluation_manifest_full220_v2.json`、`evaluation_complete_full220_v2.json`、`dev_metrics.json` 和逐图预测均已生成。
- 汇总文件：`F:/AI/fire_project/runs/phase_c_20260810/phase_c_yolo26n_dev_metrics.json`。

## 后续决策

1. 不运行 YOLO26n seed `20260722/23`。
2. Phase C 若继续，只能进入预先定义的 YOLO11n 896 分辨率单变量试验，并继续使用同一 220 dev 和冻结阈值。
3. Indoor 外部数据属于 Phase D，不能与本次架构结果混合解释。
4. 本报告只证明该固定配置未晋升，不证明所有 YOLO26n 配置均无价值。
