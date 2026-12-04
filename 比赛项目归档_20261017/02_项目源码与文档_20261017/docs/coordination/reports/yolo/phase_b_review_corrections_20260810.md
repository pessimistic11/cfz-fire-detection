# Phase B 审查更正与修复状态（2026-08-10）

## 结论

Phase B 三个 YOLO11n 权重已完成训练，可以保留；原 217 张评估、`F1=0.9170`、`CI=0.9112-0.9204` 和“val 图片丢失”结论全部撤回。修复后已在全新预测目录完成 220 张正式评估，Phase B 当前状态为 **训练与正式评估均完成**，可作为 Phase C 对照基线。

## 已确认事实

- 官方训练集实际为 `871 JPG + 9 PNG = 880`，不是 871 张。
- 官方 dev 实际为 `217 JPG + 3 PNG = 220`，不是图片丢失。
- 三张 PNG 均为正样本：`raw_fire_relabel_dp_20438.png`、`raw_fire_relabel_dp_20506.png`、`raw_fire_relabel_dp_20643.png`。
- 原脚本在数据成员和 SHA 检查中只使用 `glob("*.jpg")`，因此同时漏掉 train 的 9 张 PNG 和 dev 的 3 张 PNG。
- 原 bootstrap 对三个 seed 的汇总值重采样，不是按相同图像索引进行 paired bootstrap。
- 三个历史 run 目录缺少 `run_manifest.json`、`train_complete.json` 和 `sha_intersection_check.json`；seed21 的 `results.csv` 只保留 epoch 9-50，不能声称逐 epoch 记录完整。

## 只读诊断

使用现有 `predict_dev/labels` 补入三张 PNG、阈值保持预注册 `0.11`，得到：

| seed | TP/FP/FN/TN | F1 |
|---:|---|---:|
| 20260721 | 157/11/16/36 | 0.920821 |
| 20260722 | 157/14/16/33 | 0.912791 |
| 20260723 | 159/13/14/34 | 0.921739 |
| 三 seed 均值 | - | **0.918450** |

逐图配对 bootstrap（2000 次，seed 20260810）诊断 CI 为 `0.890859-0.941842`；三 seed 在 35 张图上预测不一致。该结果来自非原子旧预测目录，只用于验证修复逻辑，不作为正式冻结指标。

## 当前工作树修复

1. Phase B 数据扫描覆盖 JPG/JPEG/PNG/BMP/TIFF/WebP，并强制 official split 为 880/220。
2. GT 索引缺失、重复 stem、成员数不符全部硬失败，不再默认标为负样本。
3. 新预测固定写入 `predict_dev_full220_v2`，目标目录已存在时拒绝运行；保存 bbox 与置信度。
4. paired bootstrap 改为对共享图像索引重采样，并补 seed 分歧和三档最小 bbox 面积 Recall。
5. 新评估写 `evaluation_manifest_full220_v2.json` 与 `evaluation_complete_full220_v2.json`。
6. 新训练 driver 写 `train_complete.json/train_failed.json`，训练或评估失败时返回非零。

## 正式重新验收结果

三个冻结 best.pt 已分别写入全新 `predict_dev_full220_v2` 目录并完成 220 张评估：

| seed | TP/FP/FN/TN | Precision | Recall | F1 |
|---:|---|---:|---:|---:|
| 20260721 | 157/11/16/36 | 0.934524 | 0.907514 | 0.920821 |
| 20260722 | 157/14/16/33 | 0.918129 | 0.907514 | 0.912791 |
| 20260723 | 159/13/14/34 | 0.924419 | 0.919075 | 0.921739 |

- 三 seed 平均 F1：`0.918450`；标准差：`0.004019`。
- 平均 Precision：`0.925690`；平均 Recall：`0.911368`。
- paired-image bootstrap 95% CI：`0.890859-0.941842`。
- 三 seed 逐图预测分歧：35 张。
- dev inventory SHA-256：`487267939e493e4959f8535230523e126506fcda989495400f8048ab768b023e`。
- 每个 seed 均已生成 `evaluation_manifest_full220_v2.json`、`evaluation_complete_full220_v2.json`、`dev_metrics.json` 和逐图预测。

该正式结果与此前只读诊断数值一致，但证据链已由新目录推理和完成标记补齐。Phase C 已据此冻结 seed21 的 F1 `0.920821` 为同 seed 基线。

## 已完成的验收条件

1. 当前修复代码与测试已在工作树通过全项目测试；进入 Git 和纯 archive 重放仍是版本管理收尾项。
2. 已使用三个现有 best.pt 在全新目录推理完整 220 张，无需重新训练。
3. 已输出逐图预测、三 seed 均值/标准差、paired-image CI、seed 分歧和 bbox 分桶 Recall。
4. 对历史训练产物只能生成明确标注 `reconstructed` 的证据，不得伪造当时不存在的原生 manifest。
5. 三个候选按真实训练来源和 dev-derived best.pt 选择过程登记 lineage；在此之前保持 `provenance_unknown`。

## 当前代码验证

- Phase B/Qwen 定向测试：`71 passed`。
- 全项目测试：`885 passed, 9 skipped`（修复前 `869 passed, 9 skipped`）。
- `scripts/repro_check_yolo.py`：`40/40 OK`。
- `git diff --check`：通过。
- 只读真实数据检查：完整识别 `880 train / 220 dev`，dev 扩展名为 JPG + PNG。

## 事实边界

- **事实**：训练权重存在且 SHA 已记录；三张 PNG 从未丢失。
- **事实**：旧正式指标与 CI 的计算口径不满足任务书。
- **工程判断**：无需重训，先用冻结权重完成一次干净推理即可修复主要评估缺口。
- **事实**：全新预测目录的正式 220 张指标已经生成，结果见本报告“正式重新验收结果”。
- **尚未验证**：本批工作树提交后的纯 archive 重放；延迟与峰值显存的统一候选对比仍留待最终模型选择阶段。
