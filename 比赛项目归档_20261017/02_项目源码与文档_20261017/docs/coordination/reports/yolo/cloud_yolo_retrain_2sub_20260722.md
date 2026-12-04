# G3 云端 YOLO 重训（2 sub-model）事实报告（2026-07-22）

> 任务：执行 PROJECT_EXECUTION_PLAN §10.11.11.2 G3 — 仅跑 seed20260630 + seed20260631
> 配套设计 spec：`docs/superpowers/specs/2026-07-22-g3-cloud-yolo-retrain-2sub-design.md`
> 配套执行计划：`docs/superpowers/plans/2026-07-22-g3-cloud-yolo-retrain-2sub.md`
> 训练启动：2026-07-22 02:08（本地） / 2026-07-21 18:03 UTC（云端）；训练时长约 37 min 双路并发；下载 + 推理 + 报告约 20 min。
> GPU 资源：双路并发峰值约 5.5 GB 显存（nvidia-smi 实测 6.7 GB），远低于 18 GB 上限。

## 1. 一句话结论

云端 RTX 4090 重训两个 sub-model `seed=20260630` 与 `seed=20260631`（80 epoch / batch 16 / imgsz 640 / lr0 0.003 / cos-lr），220 dev F1 = **0.9018 (95% CI [0.8677, 0.9337])** 与 **0.9096 (95% CI [0.8769, 0.9388])**。**比本地主力 `risk_aware_slicecomp_conf014` 的 F1=0.9745 退化 0.065-0.073**——FN 由 1 大幅增加至 26 / 22（Recall 由 0.9942 降至 0.8497 / 0.8728），Precision 反而稳定（0.95-0.96）。**事实记录，不归因**。

## 2. 关键事实表

### 2.1 best.pt SHA-256（云端 vs 本地）

| sub-model | 云端 best.pt SHA | 本地下载后 SHA | 本地**旧** best.pt SHA |
|---|---|---|---|
| seed=20260630 | `95e13e072dfb3323c178e17b240da8e4b56e1dc08ab8b220e9d9eab8c6b4f066` | 同 | （历史本地旧 best.pt，**未读**——spec §8 不修改本地 best.pt） |
| seed=20260631 | `54ad5ec9087916fd99694e1088819bc5530870655ac89d6e43fc3506e683840a` | 同 | 同上 |

> 双侧 SHA 校验结果：bundle `cloud_retrain_2sub_seed20260630_bundle.tar.gz` SHA = `14cd9945185088394a37e3a0906514c409431eefabc6e9bcf62fd0f01d7a61f7`；bundle `..._seed20260631_bundle.tar.gz` SHA = `34e6e3149a57c98a4f8cd591f5343f028591c867f7f0c1ba52e8458f157e9ea1`。两端完全一致。

### 2.2 训练参数与状态

| 维度 | seed=20260630 | seed=20260631 |
|---|---|---|
| data.yaml 路径 | `/root/data/yolo_retrain_20260722/fire_yolo/data.yaml` | 同 |
| base model | `/root/yolo_dl/yolo11n.pt` | 同 |
| epochs | 80 | 80 |
| batch | 16 | 16 |
| imgsz | 640 | 640 |
| lr0 / lrf | 0.003 / 0.01 | 同 |
| cos_lr | True | True |
| deterministic | True | True |
| workers | 0 | 0 |
| device | 0 | 0 |
| seed | 20260630 | 20260631 |
| exit_code | 0 | 0 |
| 220 dev 验证 mAP50（ultralytics 内置） | **0.557** | **0.538** |
| 220 dev 验证 mAP50-95 | 0.272 | 0.274 |
| 双路并发实测时长 | ~37 min | ~37 min |
| 单路训练 wall clock（与 §10.12.2 smoke 34.66 s/epoch 比例一致） | ~17 s/epoch × 80 epoch = ~23 min 串行；当双路并发 CPU 争用下 ~37 min wall | 同 |

### 2.3 与本地 4 候选的 220 dev F1 对比

| 候选 | 来源 | TP | FP | FN | TN | Precision | Recall | **F1** | 95% CI | ΔF1 vs 本地主力 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `risk_aware_slicecomp_conf014` | **本地主力** | 172 | 8 | **1** | 39 | 0.9556 | **0.9942** | **0.9745** | n/a | 0.000 |
| `risk_aware_individual_conf014` | 本地 | 170 | 8 | 3 | 39 | 0.9551 | 0.9827 | 0.9687 | n/a | -0.0058 |
| `fusion6nano_conf007` | 本地 | 173 | 12 | 0 | 35 | 0.9351 | 1.0000 | 0.9665 | n/a | -0.0080 |
| `seed31_solo_conf018` | 本地 | 165 | 7 | 8 | 40 | 0.9593 | 0.9538 | 0.9565 | n/a | -0.0180 |
| **`cloud_retrain_seed20260630`** | **云端** | 147 | **6** | **26** | 41 | **0.9608** | **0.8497** | **0.9018** | [0.8677, 0.9337] | **-0.0727** |
| **`cloud_retrain_seed20260631`** | **云端** | 151 | **8** | **22** | 39 | **0.9497** | **0.8728** | **0.9096** | [0.8769, 0.9388] | **-0.0649** |

**核心观察**（事实不归因）：

1. **FN 大幅增加**：云端两个 sub-model 的 FN = 26 / 22，**远高于**本地主力 1 / `seed31_solo` 8。Recall 从 0.9942 退到 0.85-0.87。
2. **FP 反而减少**：云端 FP = 6 / 8，与本地主力 8 / `seed31_solo` 7 持平或略少。Precision 反而提升或持平。
3. **错例结构与本地主力重叠小**（见 §3）——云端不是简单的"重新发现本地已发现的难样本"，而是引入了**新 FN**。
4. **CI 区间与本地 0.9745 不交叠**：seed20260630 CI 上界 0.9337 < 0.9695（CLAUDE.md §2 门槛）；seed20260631 CI 上界 0.9388 < 0.9695。

## 3. 错例结构（事实记录）

### 3.1 与本地主力 `risk_aware_slicecomp_conf014` 的错例交集

| 集合 | seed=20260630 大小 | seed=20260631 大小 |
|---|---:|---:|
| FP 交集（与本地主力 FP 重合） | 5 / 6 | 5 / 8 |
| FN 交集（与本地主力 FN 重合） | **0 / 26** | **1 / 22** |

**关键事实**：云端新 sub-model 的 **FN 与本地主力的 FN 几乎不重叠**——本地主力只漏报 1 个，云端多漏报 26/22 个，且其中 25/21 个是本地能正确识别的样本。

### 3.2 两云端 sub-model 之间的错例交集

| 集合 | 大小 |
|---|---:|
| FP 交集（两个云端 sub-model 共有的 FP） | 5 |
| FN 交集（两个云端 sub-model 共有的 FN） | **15 / 26 / 22** |

两云端 sub-model 在 FN 集合上有 ~58-68% 的重合（15 个），说明双路训练对**同一类难样本**系统性漏报。

## 4. 盲集纪律复核

| 检查项 | 结果 |
|---|---|
| 是否访问 blind_val_v1 / blind_val_v2 / lockbox | **未访问**（本地推理仅用 `F:/AI/fire_project/datasets/fire_yolo/images/val` 220 dev，已被 `assert_not_blind_path` 守卫通过） |
| 是否访问 OpenFire | **未访问** |
| 是否访问 Indoor Fire Smoke | **未访问** |
| 是否覆盖云端 `/root/runs/` 既有目录 | **未覆盖**（用 `cloud_smoke_dual_20260721_180344_*` 标识新 run；ultralytics 自动写 `/root/runs/yolo11n_img640_seed{20260630,20260631}_lr003/`，与云端历史 Qwen run / smoke run 路径不冲突） |
| 是否修改本地 EXPECTED_SHA / candidates_val.yaml / 4 best.pt | **未修改本地 EXPECTED_SHA / 4 候选 best.pt / 4 候选 candidates_val.yaml**；仅新建独立 `candidates_cloud_retrain_2sub_20260722.yaml`（不与本地 4 候选 YAML 冲突） |
| 是否把云端密码写入脚本 / 日志 | **未写入** |
| 是否执行任何阈值/融合权重调整 | **未调整**（保留原 conf=0.18，仅 single 模式推理） |
| cloud 端 cleanup | `/root/runs/cloud_smoke_dual_*` PID/log 文件保留作为事实证据；bundle tar.gz 也保留（spec §6） |

## 5. 不做事项（spec §8）

1. 不升级 G2（7 sub-model 全量重训）
2. 不动本地 best.pt / EXPECTED_SHA / candidates_val.yaml
3. 不调 conf_threshold / 融合权重 / TTA / 切片参数
4. 不混合 Indoor / 官方数据训练
5. 不基于本次结果决定是否升级 G2——纯事实输出

## 6. 给下一会话的 4 个候选 follow-up（按事实优先级排序）

1. **数据版本对比**（低成本，高信息）：检查云端 vs 本地训练时 `data.yaml` 路径差异、文件清单是否完全一致。云端用 `/root/data/yolo_retrain_20260722/fire_yolo/`，本地用 `F:/AI/fire_project/datasets/fire_yolo/`——若两者 `images/{train,val}` 不一致，会导致训练分布差异（解释 FN 上升）。
2. **本地 RTX 4060 重训 seed20260630 + seed20260631**（~2.5 h GPU）：如果数据版本一致但云端依然退化 0.07，则跨 GPU 漂移已被实证——本地 RTX 4060 重训后的 220 dev F1 应回到 0.95+。
3. **G2 全量重训**（~5-7 h GPU）：仅在 follow-up 1+2 结论"云端硬件等价但仍有差异"时启动，否则继续 §10.10/§10.11 没做项（云端 env 钉版、split_summary 数字校验）。
4. **Qwen Indoor mixed pilot**（PLAN §3.2）：与本 G3 结果正交——Qwen 路线已确认 per-cat no-fire F1=0.0 主导问题，与 YOLO 重训正交。

## 7. 一句话状态

**G3 完成。云端 RTX 4090 重训 seed20260630 + seed20260631 全部 80 epoch 跑通、220 dev F1 = 0.9018 / 0.9096（vs 本地主力 0.9745 退化 0.065-0.073，FN 大幅增加）；事实记录，未升级 G2，未动本地任何文件。**