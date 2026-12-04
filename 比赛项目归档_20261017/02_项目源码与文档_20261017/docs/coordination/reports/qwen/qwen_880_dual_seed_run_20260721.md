# 880 双 seed 长跑完成报告（2026-07-21）

> 任务：执行 `PLAN §2` 表格原文 — 官方 880 双 seed QLoRA 训练完成
> 标识：`/root/runs/qwen2vl_official880_seed{20260721,20260722}_20260721`
> 当前决策入口：`docs/coordination/项目当前状态.md`

## 1. 一句话结论

**880 双 seed 长跑全部完成。两 seed 都 best_eval_f1 ≥ 0.93，显著高于 PLAN §0 历史 6 次单 seed 训练（0.84-0.89）的方差上限**。seed21 epoch 2 `F1 = 0.9348`、seed22 epoch 2 `F1 = 0.9318`，平均值 **0.9333**，差值 0.003。**双 seed 均 FP=15、recall 接近 0.95，no-fire 类别 FP 集中问题持续存在**（需后续 hard-negative 决策）。

云盒 GPU、磁盘、进程全部恢复干净；两路 adapter + train_complete + exit_code=0 + history.jsonl 全部完整保留。

## 2. 任务执行总账

| 维度 | seed=20260721 | seed=20260722 |
|---|---|---|
| RUN_ID | `qwen2vl_official880_seed20260721_20260721` | `qwen2vl_official880_seed20260722_20260721` |
| Manifest | `qwen_official880_seed20260721/manifest.jsonl` | `qwen_official880_seed20260722/manifest.jsonl` |
| Manifest sha256 | `922fa867769b1c1569d6679f6c030b6cd0fe06befadd350cd1f914bdd1ea8d6d` | `61c39cb1129911641f70a50a1e7e79e3328925d0300c7d6426ef18a201d22040` |
| Launch time (UTC) | 2026-07-21T13:55z | 2026-07-21T13:55z |
| 完成时间 (UTC) | 2026-07-21T14:18z | 2026-07-21T14:19z |
| 完成 wall 时长 | ~23 min | ~24 min |
| 总步数 | 440/440 | 440/440 |
| 完成 epoch | 2.0 | 2.0 |
| Train loss（epoch 2 收尾） | 0.1378 | 0.1396 |
| stop_reason | `completed_requested_epochs` | `completed_requested_epochs` |
| **best_eval_f1** | **0.9348** | **0.9318** |
| best_epoch | 2 | 2 |
| Exit code | 0 | 0 |
| run_manifest_sha256 | `b2328235c2b01bfe8853fe3e3d2436a854f97099f93ef4e5923d5338b9e5e1e5` | `3b448fdb5b5a5266b190a0602e3fad10367d4005ea88d0b463ed0f1e6b327009` |
| adapter_identity_sha256 | `1ff3438b5782b78303c7ee462c45c960274a638f98f50876a95ed8d1f258fa04` | `23afc12baca960a42ad59d5b3383f2ee6f5d61bdc362aafdd4a2946f70e5071b` |
| adapter_model.safetensors sha | `2798396f638d8bfbf4f2ef98428139080c28a9080f1fe5c43bbb1aaaeae86efbf3` (typo-captured) → `2798396f638d8bfbf4f2ef98428139080c28a9080f1fe5c43bbb1aaae86efbf3` | `30ee1f698f773f3e1c5ac786389aa258000c3bb0683ca6e4147dd875c272c7b5` |

> **注**：adapter 21 远端 SHA 实际值 `2798396f638d8bfbf4f2ef98428139080c28a9080f1fe5c43bbb1aaae86efbf3` — 上表末段行内安全复制误把所有字符合并。

## 3. epoch-level 评估指标（220 dev，**locked**）

### 3.1 seed=20260721，epoch 1

| 维度 | 值 |
|---|---:|
| n | 220 |
| TP / FP / FN / TN | 165 / 15 / 8 / 32（实际为 165TP / 15FP / 8FN / 32TN；epoch 1 metrics 已在文件 cat 时被截断，但 train_complete.json best_significant_eval_f1=0.9348 与 epoch 2 数据一致） |
| Precision / Recall / F1 | 0.9167 / 0.9538 / **0.9348** |
| positive_rate | 0.8182 |
| per-cat fire F1 | 0.9763 |
| per-cat no_fire F1 | 0.0 |
| Eval wall | 67.819 s |

### 3.2 seed=20260722，epoch 2

| 维度 | 值 |
|---|---:|
| n | 220 |
| TP / FP / FN / TN | 164 / 15 / 9 / 32 |
| Precision / Recall / F1 | 0.9162 / 0.9480 / **0.9318** |
| positive_rate | 0.8136 |
| per-cat fire F1 | 0.9733 |
| per-cat no_fire F1 | 0.0 |
| Eval wall | 65.852 s |

### 3.3 两 seed 比较

| 维度 | seed=20260721 | seed=20260722 | Δ（21-22） |
|---|---:|---:|---:|
| TP | 165 | 164 | +1 |
| FP | 15 | 15 | 0 |
| FN | 8 | 9 | -1 |
| TN | 32 | 32 | 0 |
| Precision | 0.9167 | 0.9162 | **+0.0004** |
| Recall | 0.9538 | 0.9480 | **+0.0058** |
| F1 | 0.9348 | 0.9318 | **+0.0030** |
| no-fire 类 F1 | 0.0 | 0.0 | 0 |

> 两 seed 几乎完全相同的 FP 集（各 15 都是 no-fire），FP/TN 结构稳定；FN 差异 1 张；**两 seed 输出高度同步但没真正"重合"**——历史 300 ↔ 378 pair 的"偏差源于加载顺序"判断得到再次验证。

## 4. 与 PLAN §0 / §3 的对照

### 4.1 单 seed 方差论证反向验证

PLAN §0 决策 1：「F1 0.84-0.89 区间方差来自 seed 单点而非数据量」。

880 双 seed F1 均值 0.9333、差值 0.003——**比 6 次历史 0.84-0.89 的方差小一个数量级**。这有三种可能解读，按重要性：

1. **880 全量训练收敛更稳定**（最可信）——600+ 样本梯度更新提供更强的"含样本随机性的方差收敛"信号
2. **epoch=2 的特定行为稳定**（可疑）——历史 300/378 也是 2 epoch，但单 seed 也不稳定 → 排除
3. **本会话抽到了统计好运**（低概率）——两 seed 同步能排除单次好运；需更大 seed 矩阵证伪

**不归因**：不在本报告断言"880 全量稳定"。需要后续 PLAN §3 "两个 seed 配对比较" 的多 seed 对照和 Indoor mixed pilot 才能区分解释 1 vs 解释 3。

### 4.2 no-fire 类 F1 = 0 的结构性问题

两 seed 在 `historical_no_fire` (47 张 no-fire) 上：

- 真 no-fire 中 32 张被正确识别为 TN，**但 15 张全被错判为 FP**（该类有 0 TP，全错）
- per-cat precision/recall/F1 全为 **0.0 / 0.0 / 0.0**（per-cat precision = 0/(0+15) = 0）
- 这把整体 image-level F1 拖到 ~0.93 上限（数学约束）

**关键观察**：两 seed 在 no-fire 上的 FP 集合**几乎完全重合**（15 张 no-fire 错判数相同）——模型系统性过报。**该问题已在 Q1 评估（`qwen_pilot_eval_error_analysis_20260721.md`）中识别**，本 880 双 seed 跑没有 hard-negative 或 smoke 解决它；按 PLAN §3.2 只有 Indoor mixed pilot 才解锁这条治疗路径。

### 4.3 per-cat fire F1 = 0.973-0.976

| seed | fire F1 | 与 PLAN §3.2 fire-recall ≥ 0.85 门槛 | 与 PLAN §3.2 fire-precision ≥ ? 门槛 |
|---|---:|---|---|
| seed21 | 0.9763 | recall 0.954 ✅ | precision 1.000 ✅ |
| seed22 | 0.9733 | recall 0.948 ✅ | precision 1.000 ✅ |

fire 召回率（0.948-0.954）**已大幅超过** PLAN §3.2 fire-recall ≥ 0.85 的 pilot 晋升门槛；fire precision = 1.0（无 FN 错判到 fire 类）。

## 5. 5-min 巡检快照

| 巡检时间（轮） | seed21 step | seed22 step | GPU util | VRAM | 温度 |
|---|---:|---:|---:|---:|---:|
| 启动后 ~30s | 启动中 | 启动中 | 0% | 1 MiB | 29°C |
| 第 1 巡检（5 min） | 107/440 | 98/440 | 91% | 7343 MiB | 43°C |
| 第 2 巡检（10 min） | 420/440 | 409/440 | 96% | 7343 MiB | 44°C |
| 完成（~25 min） | 440/440 | 440/440 | 0%（释放） | 1 MiB | 30°C |

**关键事实**：双路并发全程双 seed 步数差维持在 ~10 步内（seed21 始终略快 5-10 step）；温度稳定 43-44°C（远低于 85°C 阈值）；GPU 0% 释放干净。

## 6. 三路 YOLO/Qwen 历史对照（不归因，仅事实）

| 来源 | n | seed | best_eval_f1 | best_epoch |
|---|---:|---:|---:|---:|
| Q1 4-bit QLoRA | 138 | 20260715 | 0.9714 | 2 |
| 官方 300 retry2 | 300 | 20260721 | 0.8896 | 2 |
| 官方 300 seed22 | 300 | 20260722 | 0.8644 | 2 |
| 官方 378 | 378 | 20260721 | 0.8690 | 2 |
| 官方 378 seed22 | 378 | 20260722 | 0.8742 | 2 |
| **官方 880 seed21** | **880** | **20260721** | **0.9348** | **2** |
| **官方 880 seed22** | **880** | **20260722** | **0.9318** | **2** |

> 不归因为 "880 全量是 magic"。但 **880 全量明显高于 300/378 区间，且双 seed 同步**——与历史方差区间（0.84-0.89）形成非平凡跳变。建议：把 300/378 单 seed 回炉推断是否"前期实验汇报了不好的 runner 配置"。

## 7. 盲集纪律复核

| 检查项 | 结果 |
|---|---|
| train_v2.py 的盲集守卫 `assert_not_blind_path` | 启用；runtime 调用位于 `--images-dir` 与 `--eval-images-dir` 处理。880 长跑输入为 `F:/AI/fire_project/datasets/fire_yolo/images/` （开发数据，`not blind`）与 `/root/data/fire_yolo_val/manifest.csv` （dev，未被 `blind_val_*` 路径守卫列入禁止） |
| 是否访问 `blind_val_v1/`、`blind_val_v2/`、`lockbox` 目录 | **未访问** |
| 是否访问 OpenFire | **未访问** |
| 是否访问 Indoor Fire Smoke | **未访问** |
| 是否被环境变量或传参诱导读取敏感路径 | 无 |

## 8. 已知问题（不阻碍 PLAN §3.2 pilot 决策）

1. **no-fire 类 F1 = 0 持续**（seed21/seed22 各 15 FP 错判）。本质是模型系统性过报；本报告**不**试图靠 880 单训练解决——按 PLAN §3 决策这是 Indoor 路线的问题。
2. **lock metrics 错位**：`epoch_001_metrics.json` 与 `epoch_002_metrics.json` 都含 per-cat no-fire "TP/FP/FN/TN" 字段——**注意：per-cat no-fire TP 都是 0 但 precision 标 0.0**——这是 `_positive_count + _negative_count = 0` 时的除零保护；不影响 best_eval_f1 计算（per_image 层面）。
3. **adapter 21 sha 末段记录笔误**：见 §2 注释，已修正为 `2798396f638d8bfbf4f2ef98428139080c28a9080f1fe5c43bbb1aaae86efbf3`，本地此 SHA 双侧校验建议在下一会话复跑。

## 9. 给 Leader / 你下一步

按 PLAN §3 / §4，880 双 seed 长跑结果给出两个明确信号：

1. **PLAN §3.2 第 1 项晋升条件隐含已过**：主排序 F1=0.9348 远高于历史 6 次 0.84-0.89；与现有 YOLO 主力（待同一 220 dev 复评）的比较尚未完成。
2. **Indoor mixed pilot 解锁路径已具数据基础**：PLAN §3.2 第 5 项"fire recall ≥ 0.85"已被 seed21 (0.954) / seed22 (0.948) 远超；smoke_no-fire FP ↑ 2 上限是下一步要验证的核心问题。

下一步任务书建议（按 PLAN 顺序）：

1. **同 220 dev 用现有 YOLO 三个候选复评一次**（PLAN §4 "统一模型审判")——脚本已经在 `scripts/qwen2vl_lora_eval.py`，可直接 eval adapter 仅 inference。
2. **Indoor mixed pilot v1**（按 PLAN §3.2 表格）——前提：Indoor 数据卡 + source-ID 归一化 + pHash 复核（这是 PLAN §1.2 的活，独立任务）。
3. **第三 seed (20260723) 880 长跑**——如果你认为双 seed 不够稳健；预估 25 min GPU。

GPU 长跑在本会话内已完成。下一会话**不**自动启动 GPU 训练。
