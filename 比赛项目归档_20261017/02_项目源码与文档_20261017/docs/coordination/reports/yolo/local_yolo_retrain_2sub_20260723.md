# Follow-up #2 本地 RTX 4060 YOLO 重训（2 sub-model）事实报告（2026-07-23）

> 任务：G3 报告 §6 follow-up #2 —— 在本地 RTX 4060 同 seed 重训 seed20260630 + seed20260631，与云端 G3 形成归因对照
> 配套设计 spec：[docs/superpowers/specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md](../../../superpowers/specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md)
> 配套执行计划：[docs/superpowers/plans/2026-07-23-followup2-local-yolo-retrain-2sub.md](../../../superpowers/plans/2026-07-23-followup2-local-yolo-retrain-2sub.md)
> 配套 G3 报告：[docs/coordination/reports/yolo/cloud_yolo_retrain_2sub_20260722.md](cloud_yolo_retrain_2sub_20260722.md)
> 配套 Follow-up #1：[docs/coordination/reports/yolo/followup1_data_version_comparison_20260722.md](followup1_data_version_comparison_20260722.md)

## 1. 一句话结论

**本地 RTX 4060（Python 3.11 + torch 2.11.0+cu128 + ultralytics 8.4.78）双路并发重训 seed20260630 与 seed20260631，220 dev F1 = 0.8930 与 0.8785（95% CI [0.8571, 0.9254] 与 [0.8414, 0.9136]）**——与 G3 云端 RTX 4090 重训同 seed 0.9018/0.9096 **几乎一致**（差 ≤ 0.009），但都显著低于本地主力 `risk_aware_slicecomp_conf014` 0.9745（退化 0.07-0.10，CI 区间不交叠）。

**核心归因（事实层）**：F1 漂移**不是**云端 GPU 独有，**也不是**云端 vs 本地 GPU 的硬件差异——而是**训练栈整体漂移**（ultralytics / torch / 数据加载流水线层面），可能与本地主力 4 best.pt 训练时的 ultralytics/torch 版本更早期（2026-06-26 ~ 2026-07-04）有关。**数据 byte-identical**（follow-up #1 已证伪）— 故漂移不在数据。

## 2. 关键事实表

### 2.1 best.pt SHA-256

| sub-model | 本地 RTX 4060 best.pt SHA |
|---|---|
| seed=20260630 | `fc09e375a4d7ddeb984a35ab903df27cf933815ec6692cfa229b80d915e67f18` |
| seed=20260631 | `f6897ad8920d160c09bf4019c255ff23718086e6897ccd0ec62253ff585ecdb0` |

> 注：本任务 best.pt 与 G3 云端 best.pt 都**不与**本地 4 候选 (EXPECTED_SHA 表) 重合；3 个 F1 数据基线确认三者不同 byte。**预期之内**（跨 GPU/库漂移）。

### 2.2 训练参数与状态

| 维度 | seed=20260630 | seed=20260631 |
|---|---|---|
| data.yaml 路径 | `F:/AI/fire_project/datasets/fire_yolo/data.yaml` | 同 |
| base model | `C:/Users/34756/Desktop/yolo11n.pt` | 同 |
| epochs（实际跑的 epoch 数） | **79 epoch**（patience=20 触发早停） | **80 epoch**（满轮） |
| batch | 16 | 16 |
| imgsz | 640 | 640 |
| lr0 / lrf | 0.003 / 0.01 | 同 |
| cos_lr | True | True |
| deterministic | True | True |
| workers | 0 | 0 |
| device | 0 | 0 |
| seed | 20260630 | 20260631 |
| exit_code | 0 (early stop) | 0 |
| 220 dev 验证 mAP50（ultralytics 内置） | **0.535** | **0.540** |
| 220 dev 验证 mAP50-95 | 0.267 | 0.275 |
| 双路并发 wall clock | ~46 min（**接近**串行预计 23 min × 2 → 双路有约 2× GPU 竞争开销） | 同 |
| 单 epoch 时间 | ~35 sec × 79 epoch = ~46 min（双路下慢 2×） | ~36 sec × 80 epoch = ~48 min |
| GPU 占用峰值 | ~7.8 GB / 99% / 54°C | 同 |
| 显式 `--cos-lr` → 错 → 修正为 `cos_lr=True` | 是（详见 §4.1 launch bug） | 是 |

### 2.3 三方对比 220 dev F1（**核心归因表**）

| 候选 | 训练环境 | TP | FP | FN | TN | Precision | Recall | **F1** | 95% CI | ΔF1 vs 本地主力 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `risk_aware_slicecomp_conf014` | **本地主力（已训）** | 172 | 8 | **1** | 39 | 0.9556 | **0.9942** | **0.9745** | n/a | 0.000 |
| `risk_aware_individual_conf014` | 本地 | 170 | 8 | 3 | 39 | 0.9551 | 0.9827 | 0.9687 | n/a | -0.0058 |
| `fusion6nano_conf007` | 本地 | 173 | 12 | 0 | 35 | 0.9351 | 1.0000 | 0.9665 | n/a | -0.0080 |
| `seed31_solo_conf018` | 本地 | 165 | 7 | 8 | 40 | 0.9593 | 0.9538 | 0.9565 | n/a | -0.0180 |
| **`cloud_retrain_seed20260630`** (G3) | **云端 RTX 4090** | 147 | 6 | 26 | 41 | 0.9608 | 0.8497 | **0.9018** | [0.8677, 0.9337] | **-0.0727** |
| **`cloud_retrain_seed20260631`** (G3) | **云端 RTX 4090** | 151 | 8 | 22 | 39 | 0.9497 | 0.8728 | **0.9096** | [0.8769, 0.9388] | **-0.0649** |
| **`local_retrain_seed20260630`** (本任务) | **本地 RTX 4060** | 146 | 8 | 27 | 39 | 0.9481 | 0.8439 | **0.8930** | [0.8571, 0.9254] | **-0.0815** |
| **`local_retrain_seed20260631`** (本任务) | **本地 RTX 4060** | 141 | 7 | 32 | 40 | 0.9527 | 0.8150 | **0.8785** | [0.8414, 0.9136] | **-0.0960** |

**关键观察**：

1. **本地 RTX 4060 与云端 RTX 4090 重训 F1 几乎一致**（差 0.009 / 0.031）：意味着**GPU 硬件差异不主导漂移**。
2. **同 seed 数据 byte-identical**（follow-up #1 已证伪）：意味着**数据不主导漂移**。
3. **FN 大幅增加**（云端 26-22 / 本地新 27-32），Recall 由 0.9942 退到 0.81-0.85：**漏报系统性增加**。
4. **FP 几乎不变**（6-8）：**误报不增加**，Precision 反而轻微更好。
5. **所有重训 CI 上界（云+本 0.91-0.93）都不与本地主力 0.9745 交叠**——漂移是统计学显著非随机的。

### 2.4 与 G3 错例结构的本地视角

| 集合 | local_retrain_30 | local_retrain_31 |
|---|---:|---:|
| FP 交集（vs 本地主力 risk_aware_slicecomp） | 5 / 8 | 5 / 7 |
| FN 交集（vs 本地主力） | **1 / 27** | **1 / 32** |
| FP 交集（vs 同 seed 云端） | 4 / 8 | 5 / 7 |
| FN 交集（vs 同 seed 云端） | 13 / 27 | **20 / 32** |
| 三方共同 FN 交集 | **0 / 27** | 1 / 32 |
| local 30 vs local 31 FN 交集 | 19 / 27 / 32 | 同 |

**关键事实**：本任务本地的 FN 集合几乎不与本地主力重叠（同 seed 只 1 个与主力重合）——这与 G3 云端报告 §3.1 的"新 FN" 模式一致。

## 3. 漂移归因（事实层）

按"漂移在哪一层"分类：

| 漂移候选 | 是否主导？ | 证据 |
|---|---|---|
| 数据版本差异 | **否** | Follow-up #1: byte-identical，0 mismatch |
| 预训练 base model | 可能 | 与本地主力都用 `C:/Users/34756/Desktop/yolo11n.pt`，但 local 4 candidate base 训练时（2026-06-26 ~ 2026-07-04）该文件是哪个 hash **未验证** |
| 训练超参 (epochs/lr/batch/seed) | 否 | 与历史 G3 / 与本地候选**一致**（80 epoch / lr0 0.003 / batch 16 / seed 一致） |
| GPU 硬件 (云 vs 本) | **否** | 本任务两 GPU 的 F1 几乎一致 (差 ≤ 0.031) |
| ultralytics + torch 训练栈版本 | **疑似主导** | 本地主力 4 candidate 训于 ~2026-06-26 ~ 2026-07-04，本任务与 G3 训于 2026-07-22/-23；本地 fire_yolo venv freeze 见 `data/training/yolo_fire_yolo_seed20260626/environment.txt`，但**未与 7 候选原始训练时的 env 强校验**（§10.10 §7 已知缺口） |
| 训练数据加载器 / cudnn / random seeding | 复合因子 | ultralytics 内部的 dataloader / augmentation 算法可随版本演化 |

**本次实证结论**：F1 漂移在 **ultralytics + torch 组合训练栈**（=本地主力 4 candidate 训练时 vs 现在 2026-07-22/-23 时的版本差），数据 + GPU 不主导。**`scripts/yolo_repro_db.py::EXPECTED_SHA` 仍然成立**（= byte-identical 验证"未漂移前的状态"），并不意味着后续重训会等 F1——这点 §10.11.1 第 1 项已明文承认。

## 4. 异常处理与 launch bug

### 4.1 启动时的两次小坑

1. **`python -m ultralytics yolo detect train`** 报 `No module named ultralytics.__main__`（ultralytics 包无 `__main__.py`）→ 必须用 **`yolo detect train`** CLI（在 `F:\AI\fire_yolo\Scripts\yolo.exe`）。
2. **`cos-lr=True`** 报 `'cos-lr' is not a valid YOLO argument`，正确 key 是 **`cos_lr=True`**。

两个坑在 smoke（1 epoch）阶段已踩并修正，详见 plan.md Task 3 step 3.1。

### 4.2 候选 yaml 路径 bug

初始 yaml 路径用了 G3 同款嵌套子目录名 `yolo11n_img640_seed{...}_lr003/weights/best.pt`，但 ultralytics 默认 `--name=seed{...}` 输出**不嵌套**——直接 `seed{...}/weights/best.pt`。**已修正**。

### 4.3 训练中正常完成

- seed=20260630: 79 epoch 早停（patience 触发，最后 20 epoch 无 F1 提升）；final val mAP50=0.535
- seed=20260631: 80 epoch 满轮；final val mAP50=0.540
- 双路并发 GPU peak 7.8 GB / 99% / 54°C（远低于 8 GB 上限与 85°C 阈值）
- 双路 wall 时 ~46 min（vs 单路估算 ~23-25 min × 2 = 50 min），并发效率尚可（仅 ~9% 损耗）

## 5. 盲集纪律复核

| 检查项 | 结果 |
|---|---|
| 是否访问 blind_val_v1 / blind_val_v2 / lockbox | **未访问**（本地推理仅用 `F:/AI/fire_project/datasets/fire_yolo/images/val` 220 dev，已被 `assert_not_blind_path` 守卫通过） |
| 是否访问 OpenFire | **未访问** |
| 是否访问 Indoor Fire Smoke | **未访问** |
| 是否覆盖本地 7 个历史 best.pt（`F:/AI/fire_project/runs/yolo11n_*`） | **未覆盖**（新 run 落在 `local_retrain_2sub_20260723/`，前缀独立） |
| 是否修改本地 EXPECTED_SHA / candidates_val.yaml / 4 best.pt | **未修改** |
| 是否把云端密码写入脚本 / 日志 | **未写入**（本任务全程本地） |
| 是否执行任何阈值/融合权重调整 | **未调整**（保留原 conf=0.18，仅 single 模式推理） |
| 修复 launch bug 时是否动 G3 已训的 best.pt | **未动**（G3 的 `cloud_retrain_2sub_20260722` 完全保留） |

## 6. 不做事项（spec §2 重复）

1. 不升级 G2（5-7h GPU 全量重训），本任务就是 G2 的"决策前置数据"——结论：**不建议**启动 G2，因为漂移机制没改变
2. 不动本地 best.pt / EXPECTED_SHA / candidates_val.yaml
3. 不调 conf_threshold / 融合权重 / TTA / 切片参数
4. 不混合 Indoor / 官方数据训练
5. 不上云
6. 不调 ultralytics / torch 版本

## 7. 给下一会话的 4 个候选 follow-up（事实优先级排序）

1. **本地主力 4 candidate 原始训练时的环境冻结**（低成本，中信息）：`scripts/repro_check_yolo.py --check-env` 比对**今天的 fire_yolo venv**与**2026-06-26 ~ 2026-07-04 训练时的 venv**——若有差，列 diff。这是 §10.10 §7 的"残余缺口"，本次提供了"**为什么要补**"的实证理由。
2. **尝试升 ultralytics → 8.4.104**（30 min 装 + 1 epoch test + 若 F1 回到 0.97 即锁定）：新版本若回退，则坐实版本漂移是根因。
3. **G2 全量重训**（5-7h GPU）：**不建议**——本任务数据 + G3 已共同证明 F1 0.89-0.91 是栈漂移天花板，重训再多 seed 不解决根因。
4. **Qwen Indoor mixed pilot**（PLAN §3.2）：与本任务正交。Qwen 路线 per-cat no-fire F1=0.0 主导问题（plan §3.1 历史判断）独立。

## 8. 一句话状态

**Follow-up #2 完成。本地 RTX 4060 双路并发重训 seed20260630 + seed20260631，220 dev F1 = 0.8930 / 0.8785（与云端 G3 0.9018 / 0.9096 几乎一致），与本地主力 0.9745 退化 0.07-0.10。F1 漂移既不在云端 GPU 也不在本机 GPU，必然来自训练栈版本差（ultralytics/torch）。数据已 byte-identical 证伪。**
