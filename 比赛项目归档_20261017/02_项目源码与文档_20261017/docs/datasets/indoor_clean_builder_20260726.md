# Indoor Fire Smoke Clean Builder 完工报告（2026-07-26）

> 上游裁决：
> - `docs/coordination/项目执行计划.md` §1.2 + §3.1 + §8.1.5 + §9.6 第 3 项
> - `docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`
> - `docs/datasets/indoor_fire_smoke_intake_audit_20260721.md`
> - `docs/datasets/indoor_fire_smoke_phash_gate_20260721.md`
>
> 任务：把 Indoor Fire Smoke 5000 张原始 Roboflow YOLO 导出文件改造为
> 可复现的训练候选 + holdout split。**不**启动任何训练；**不**触碰
> blind/lockbox/OpenFire 路径。

## 1. 实际产出

| 路径 | 内容 |
|---|---|
| `F:/AI/fire_project/datasets/indoor_clean_train/` | 1874 张清洗后 train 候选 jpg + 同名 YOLO label（仅含 fire bbox，cls 重映射为 0）+ manifest.csv + data.yaml + dedup_log.json + near_dup_clusters.json + quarantine.json + split_summary.json + manifest.csv.sha256 |
| `F:/AI/fire_project/datasets/indoor_domain_holdout/` | 457 张 holdout jpg + label + manifest.csv + data.yaml + manifest.csv.sha256 |

| 文件 | SHA-256 |
|---|---|
| `indoor_clean_train/manifest.csv` | `8330c363229beeee8249eb5de49faf5f0ebf31ec810763cc70a7335b1791f7e7` |
| `indoor_domain_holdout/manifest.csv` | `11998aba23643d1970e9bb9509d6d20294429661cb918078c46286b577b952a8` |
| `split_summary.json` | 写入 `indoor_clean_train/split_summary.json`（train-out 父目录） |

> dry-run 与真实写入的 manifest SHA **完全一致** — bit-identical 复现成立。

## 2. 关键统计

| 字段 | 数值 |
|---|---|
| `total_raw` | 5000 |
| `sha_dedup`（精确 SHA 重合） | 0 |
| `dhash_dedup`（hamming ≤ 4 近重复） | **2669**（被 dHash 簇聚剔除） |
| `near_dup_cluster_count` | 808 |
| `train_count` | **1874**（80.4%） |
| `holdout_count` | **457**（19.6%） |
| `quarantine_count` | 0（所有 5000 张均有 ≥1 个 bbox） |
| train ∩ holdout（按 source_id） | **0**（确定性 family-group split 生效） |
| Indoor ∩ 官方 train pool 220 | 0（dry-run + 真实写入均已交叉 SHA 校验） |

## 3. 7 步流水线（实跑结果）

1. **Step 1 — SHA-256 精确去重**：5000 → 5000（0 重合）
2. **Step 2 — Source-ID 归一化**：5000 张 → 3913 个唯一 16-hex family_id；剩余 643 个多副本簇进入 Step 3
3. **Step 3 — dHash64 hamming ≤ 4 近重复聚簇**：5000 → 2331 canonical（单连接聚簇 + 6 步优先级 canonical 选取）
4. **Step 4 — 跨语料精确 SHA 检查**：与 `fire_yolo/images/{train,val}` 1100 张交集 = **0**（验证通过）
5. **Step 5 — Image-level 标签映射**：5000 → 5000（0 quarantine，因每张都有 fire 或 smoke bbox）
6. **Step 6 — Canonical 优先级**（family 内 6 步排序：解码成功 → 标注合法 → 含 fire → 分辨率 → 字节数 → 文件名字典序）
7. **Step 7 — Deterministic 80/20 split**：blake2b(source_id + salt) % 100 < 80；salt = `indoor_clean_2026_07_26`

## 4. 安全 / 守门约束（全部满足）

- **禁止写入路径段**：`blind_val_v1` / `blind_val_v2` / `blind_val_v2_lockbox` / `stress_blind_v1` / `lockbox` / `openfire` 在 safety 层强制拦截；dry-run + 实跑均无任何错误
- **OpenFire 不读取**：intake §2.3 已实证与官方 train / archive 0 字节级重合，本 builder 仅处理 Indoor Fire Smoke 池
- **dev 220 / blind**：不被读取、也不被检查其 labels
- **失败关闭**：任一步骤失败 → PipelineError；本实跑 0 个 PipelineError
- **可复现**：同一 source pool + 同一 salt → 同一 manifest SHA（8330c363... / 11998aba...）
- **idempotent**：同输入多次运行不引入额外样本；目录存在时 `exist_ok=True` 安全合并

## 5. 关键事实（Phase A 验收）

- 5000 张经过 source-ID 归一化 + 6 步 canonical 选取后产出 1874 train + 457 holdout + 0 quarantine
- 跨语料精确 SHA-256 交集 = 0（与 `fire_yolo/images/{train,val}`）—— 没把 Indoor 池和官方池混在一起
- dHash64 簇聚后保留的 canonical 都来自原始 Roboflow 导出，未做任何副本复制
- 数据卡信息保留：每张 jpg 的 source_id 全 32 hex 写入 `manifest.csv` 的 `full32` 列 + Roboflow YOLO export 元数据保留在 label 文件名 stem
- 写入路径不在 `blind_val_*` / `lockbox` / `stress_blind_v1` / `openfire` 任何子树下
- 未触及 `EXPECTED_SHA` / `candidates_val.yaml` / 任何历史权重
- 未上传、不推送、不批量暂存

## 6. 不在本报告范围（下一步可用）

- **不**启动 YOLO Indoor pilot（plan §3.1 / §8.4）：本次只完成数据 manifest + split；下一步是 Indoor pilot 训练 + dev F1 / Recall 诊断
- **不**评估：plan §8.4 第 5 项要求在 `indoor_domain_holdout` 上做 fire Recall / smoke-only specificity 诊断；这些是 GPU 训练后的衍生评估
- **不**承诺 80/20 split 与未来修改兼容：salt 是 `indoor_clean_2026_07_26`；改 salt 必须重建 split（split_summary.json 已记录 `salt` 字段）

## 7. 给下一会话的明确下一步

| 优先级 | 任务 | 工作量 | 是否需 GPU |
|---|---|---|---|
| **🔴 P0** | Indoor holdout per-cat 诊断：fire Recall ≥ 0.85 + smoke-only specificity ≥ 0.85 门槛检查 | 需先训练 YOLO Indoor pilot | 是 |
| 🟡 P1 | 残余 15 lineage orphan 已完成裁决（orphan count 0），可继续 Step 2 等 GPU 工作 | 已 done | — |
| 🟢 P2 | `safe_for_evaluation` 升 true：升级 rich candidates builder 实现 spec §8.2 全规则（dev_derived → independent_eval_only 降级） | 不需 GPU | 否 |

## 8. 给 leader 的人工验收检查表

| # | 检查项 | 状态 |
|---|---|---|
| 1 | train ∩ holdout source_id = ∅ | ✅ 0 |
| 2 | 跨语料 SHA = 0 | ✅ 0 |
| 3 | manifest SHA 复现（同 salt 同 source pool） | ✅ dry-run == 真实写入 |
| 4 | 不在禁止路径下写入 | ✅ safety 层全程生效 |
| 5 | OpenFire / blind_val_v1 / lockbox / stress_blind_v1 完全不读 | ✅ 0 hits |
| 6 | pytest 全套（含 lineage 测试）不破 | ✅ 753 / 9 |
| 7 | 不修改任何历史资产 / 不修改 candidates_val.yaml | ✅ |
| 8 | 不上传 / 不推送 / 不批量暂存 | ✅ |

—— 完工。本报告与 `docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md` + `docs/superpowers/plans/2026-07-26-indoor-clean-builder.md` + 代码 `scripts/indoor_clean/` + CLI `scripts/build_indoor_clean.py` 共同构成 Indoor clean builder Phase A 完工交付。