# 达标候选B阶段生产交付与V_official后验登记

更新：2026-10-08。范围：执行计划 `达标候选交付与F1继续提升执行计划_20261007.md` §10.2「立即交付F_official和透明登记的V_official」与项目当前状态「剩余（均不需云主机）」清单的本地完成部分。**本次未连接云主机、未运行GPU、未产生费用、未改动任何已封印件与来源绑定文件。** C阶段（D-Fire 2000白名单）仍由用户指定方推进；外部训练分支未启动；`pipeline.sh` 未重跑。

所有数字为反复研究数据上的来源隔离内部验证（OOF），非官方成绩、非独立盲测；生产阈值仅为提交阈值的一次选择，不是新泛化成绩。

## 1. 本地核验（交付前，2026-10-08）

| 检查项 | 结果 | 证据 |
|---|---|---|
| 回收双包重算 | 逐成员SHA与字节、`pack_sha256` 重算，与 `pack_manifest`、验收回执、验收汇总四方相等 | F_official `4cf9928920a3ceac…`（28成员/762,030,235字节）；V_official `8d635cd4400ade37…`（25成员/745,693,143字节）；0坏件 |
| 包内代码成员 vs 本地仓库 | 21/21 逐字节相同（两包一致）→ 本地仓库即第五轮封印修订 | `code/scripts/...` 全部成员SHA等于对应本地源文件 |
| 包内模型副本 vs 回收fits | F 4/4、V 1/1 全等（包内副本 == fits树 == pack_config 记录，含回执SHA） | `FINAL_VISUAL` `ccfb5614…`；YN 21/22/23 `574fb528…`/`c4a4f587…`/`03483e5e…` |
| 上传包回环 | code tar `6515ea706337a906…`（42成员）、reference tar `24849f1873f98c16…`（5成员）、两份members清单SHA一致；本地42+5逐件等于清单 | 与 `package_manifest_20261007.json`（`af158b78…`）逐项相符 |
| 本地来源绑定复算 | `dc7556ea5d0f5935…`（与第五轮记录相等；30来源） | `object_sha(source_binding())` 重算 |
| N3/官方保护清单 | 6/6 未变 | 三权重 `b055b0b0…`/`842b084d…`/`957b9c5a…`；`n3_yolo_final_20260820.json` `3e65bca5…`；`deployment_b0.json` `3579240288…`；`official1100_grouped_folds.csv` `30b9510b…` |
| 冻结候选基线记录 | `configs/frozen_candidates/20260830_n3_submission_baseline.json` `15c1f598…` 未改 | 同上 |

本地核验回执：`F:/AI/fire_project/dist/f1_candidate_delivery_20261007/local_pack_verification_20261008.json`（`2868be6896f067ff…`）。

## 2. F_official 交付登记

- **身份**：`0.5 × YN_3seed_mean + 0.5 × adapted_visual_probability`；阈值 `0.15372359783699113`（五Eo来源OOF合并池1100张一次选择，score≥threshold）。
- **内部OOF**：F1 0.9064906490649065、Recall 0.9537037037037037、Precision 0.8637316561844863；tp824/fp130/fn40/tn106；gate 0.894130 通过（筛选通过，非官方成绩）。
- **包**：`4cf9928920a3ceac06c7bba13d918caa2b2e63c248fb9b0d750fee26d1e09bf1`；manifest `1e4a26a8ed58cd5c…`；28成员；本地路径 `F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official`；云端原件随实例磁盘保留。
- **模型成员**：vision `fcd690bc85ff3e26…`（config `b1b2481a…`）；visual `ccfb5614a3b36290…`；YN三seed `574fb528…`/`c4a4f587…`/`03483e5e…`。
- **验收事实**（回执 `af2c2581f1c0fee9…`，19:20:53Z）：6张官方1100真实样本；双次重载分数全等；拒绝6类无效提交；`near_threshold=[]`；YN检测器双评确定；构造灰度/EXIF副本结构检查通过（记录分数 0.0031726… / 0.9984988…，非标签等价断言）；执行环境 python 3.11.17 / torch 2.11.0+cu128 / cuda 12.8 / RTX 4090 D / bf16；matmul TF32关闭（契约 `tf32:false`），cudnn allow_tf32为PyTorch默认并如实记录。
- **推理入口**（显式候选入口；N3默认入口保留）：

```text
python -m scripts.f1_candidate_delivery_20261007.predict \
  --pack "F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official" \
  --images <图片目录或JSON清单> --out <新目录>
```

按冻结配方在 CUDA 上运行、离线加载（`HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`，不联网取权重）；输出 `detailed_scores.csv`、官方整数 `submission.json`、成员/运行回执；输出目录已存在即拒绝（一次性）。单张/批量标签一致由逐图固定21视图分块前向的冻结配方保证（batch仅改变I/O顺序）。

## 3. V_official 透明后验登记

- **身份与边界**：原协议消融 `visual_only`；现按计划透明登记为**结果可见后选择的候选**——不追改原主判定、不改名旧主实验、不重复相同30次矩阵制造"新确认"；共享同一生产视觉权重（同一 `FINAL_VISUAL` last.pt 与 `vision_weights`）。
- **内部OOF**：F1 0.923257176、Recall 0.912037、Specificity 0.766949、ROC-AUC 0.906110、PR-AUC 0.968723；tp788/fp55/fn76/tn181。
- **阈值**：`0.014730332884937525`（独立视觉阈值，同一来源OOF池与同一选择流程；选择即提交阈值）。
- **包**：`8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a`；manifest `b218d3b39a4981ed…`；25成员（不含YN）；本地路径 `.../accept/packs/V_official`；验收回执 `4fe43b259a39be1f…`（19:21:02Z，6样本、重载全等、拒6类无效提交）。
- **替换规则**：替换已交付候选须优于当前最优已验收候选，按完整F1、Recall、实际推理耗时依次排序，不能按来源选择赢家。

## 4. 默认入口与冻结状态

- **N3 默认入口保持不变**（阈值 `0.03267567345`，内部OOF F1 0.889130/Recall 0.946759；基线记录 `15c1f598…` 未改）；本登记只新增显式候选入口，**不切换默认**；默认切换须在模型包验收后另有明确记录。
- 生产阈值来源OOF一次选择，不作为新成绩；不重跑旧 `pipeline.sh`；不读取任何官方测试数据。
- 机器可读登记：`F:/AI/fire_project/dist/f1_candidate_delivery_20261007/candidate_delivery_registration_20261008.json`（含两候选的包SHA、模型成员SHA、阈值、验收/资格回执SHA、入口与下一云节点）。

## 5. 费用与回收事实

- 云端会话 `seeta-4090d-20261008`（2026-10-07T15:20:16Z 起，RTX 4090 D）：4fit 4/4 VERIFIED（`ALL_FITS_DONE 18:39:20Z`）→ accept 双包 ACCEPTED（19:21:02Z）→ 回收 1289/1289 → 账本关闭（`ended_at_utc 19:28:09Z`，勘误：实际关机提交19:28:16Z晚22秒≈0.011元，不追改已关闭账本）→ 关机并经多次SSH超时核验离线。
- 回收：`f1_delivery_r5_recovery_20261008.tar` `79d6973471185e73…`（1289成员/2,296,801,280字节）→ `recovered/` 1289/1289逐成员SHA核验、0失败；索引 `recovery_index_20261008.json` `c0f65dcc…`。
- 账本口径：累计支出 `32.37568888888888888888888888` 元（其中本轮会话约 7.814 元，低于用户确认的 11.28元/6小时封顶；封顶为失控保护上限而非预付款）；费率 1.88元/h 为同型号口径，容器内不可读平台计费页，平台实付未核实；200元规划下口径余额约167.62元。
- 用户侧待办：在 AutoDL 控制台确认实例（端口44561）已停止且不再计费。

## 6. 仍需云主机的下一节点（先估算确认，不自行开机）

1. **外部分支 D/E/F**：前置为 C 阶段2000张语义白名单（由用户指定方推进）与外部阶段范围确认；GPU侧真实数值/并行/吞吐核定（D）与 1次外部预训练＋5先导（E/F）均需云主机。按新付费阶段规则先实测估算并经用户确认。
2. **predict 实测 / 评委演示等新用途**：按新付费阶段规则先估算确认。
3. 云端再开机的容量核验：计划要求数据盘新增可用≥90GB（外部prefix前）；平台实时价格须开机后重核，不沿用旧值。

## 7. 交付前检查

- `pytest tests/test_f1_candidate_delivery_20261007.py tests/test_external_visual_adaptation_20261007.py tests/test_rev2_full_review_statistics_20261007.py`：**64项通过**（交付30＋外部9＋复核统计25）。
- 本地核验回执 `2868be68…`、保护清单与包SHA核对见§1；`python scripts/project_maintenance_20261002.py --links` **通过（1994文件/340链接/0错误，含本页与审核汇报的最终复核）**。
- 命名：本页以 `_20261008` 结束；未扩充历史命名白名单。

## 8. 资产落点

| 资产 | 位置 | SHA |
|---|---|---|
| 交付登记（机器可读） | `F:/AI/fire_project/dist/f1_candidate_delivery_20261007/candidate_delivery_registration_20261008.json` | `86c6e7c1d0f50b326fc38b82e589c2a2f5cc5b03fa720100e0e721b3e5798269` |
| 本地核验回执 | 同目录 `local_pack_verification_20261008.json` | `2868be6896f067ff…` |
| 双包（交付物） | `.../cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/{F,V}_official` | `4cf99289…` / `8d635cd4…` |
| 回收tar与索引 | `.../cloud_results_20261008/` | `79d69734…` / `c0f65dcc…` |
| 监控日志 | `F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/monitoring_log_20261007.md` | — |
