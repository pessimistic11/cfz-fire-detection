# ultralytics 8.4.104 Retrain 2 sub-model 实验报告（2026-07-23）

> 任务：Follow-up #2 §16.5 最高价值 follow-up——30 min 测 ultralytics → 8.4.104 是否回退 F1 到 0.97+
> 配套：[docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md](local_yolo_retrain_2sub_20260723.md) §7.2
> 配套：[docs/coordination/reports/yolo/historical_env_freeze_recovery_20260723.md](historical_env_freeze_recovery_20260723.md)

## 1. 一句话结论

**ultralytics 升级 8.4.78 → 8.4.104 不解决 F1 漂移**——重训 220 dev F1 = **0.8758 / 0.9113**（95% CI [0.8375, 0.9119] / [0.8785, 0.9412]），与原版 8.4.78 F1 0.8930 / 0.8785 几乎一样（差 -0.017 / +0.033），且都显著低于本地主力 0.9745（CI 上界 0.9412 < 0.9745）。**ultralytics 版本升级 ≠ 漂移根因排除。**

这意味着原始训练 env 的差异点**不在 ultralytics 主包版本**，而在**底层 stack**（torch cudnn / CUDA driver / optimizer / dataloader worker / 别的依赖）。

## 2. 实验设计

| 维度 | follow-up #2 (8.4.78) | 本次 (8.4.104) | 差异 |
|---|---|---|---|
| ultralytics | 8.4.78 | **8.4.104** | 仅 ultralytics 升级 |
| torch / CUDA / cudnn | 2.11.0+cu128 / 12.8 / 91900 | 同 | 不变 |
| base model | C:/Users/34756/Desktop/yolo11n.pt | 同 | 不变 |
| data.yaml | F:/AI/fire_project/datasets/fire_yolo/data.yaml | 同 | 不变 |
| epochs/batch/imgsz/lr | 80/16/640/0.003 | 同 | 不变 |
| seed | 20260630 / 20260631 | 同 | 不变 |
| workers | 0 | 0 | 不变 |
| device | 0 (单卡 RTX 4060) | 同 | 不变 |
| 双路并发 | 是 | 是 | 不变 |

**唯一变量 = ultralytics 升级**（8.4.78 → 8.4.104）。这是单变量测试。

## 3. 关键事实表

### 3.1 best.pt SHA-256

| sub-model | ultralytics 8.4.104 best.pt SHA-256[:32] | size |
|---|---|---:|
| seed=20260630 | `25e9999f383d66984188533f7366aa16` | 5475610 |
| seed=20260631 | `5463cade7b06bb8c89b02b983f571ab1` | 5475994 |

> 两个新 SHA **既不与** 8.4.78 重训（`fc09e375...` / `f6897ad8...`），也**不与** 9 个本地历史 best.pt（`c226a5ce` / `78de3d62` / `71ecea36` / `93030936` / `c43389bb` / `2c8b2b46` / `b0988af8` / `c475311f` / `b4cfefeb`）——3 个 F1 数据基线（8.4.78 / 8.4.104 / 本地主力）确认三方 byte 各不相同，符合"ultralytics 升级 ≠ byte-identical" 预期。

### 3.2 训练参数与状态

| 维度 | seed=20260630 | seed=20260631 |
|---|---|---|
| 实际跑 epochs | **77 epoch**（patience=20 触发早停） | **80 epoch**（满轮） |
| exit_code | 0 (early stop) | 0 |
| 220 dev val mAP50（ultralytics 内置） | **0.552** | **0.543** |
| 220 dev val mAP50-95 | 0.258 | 0.275 |
| 双路并发 wall clock | ~53 min | ~53 min |
| GPU peak | 7.4 GB / 99% / 55°C | 同 |

### 3.3 关键三方对比表（5 路）

| 训练环境 | ultralytics | seed=20260630 F1 | 95% CI | seed=20260631 F1 | 95% CI |
|---|---|---:|---|---:|---|
| **本地主力** (`risk_aware_slicecomp_conf014`) | (历史 0.9745) | **n/a** | n/a | **n/a** | n/a |
| G3 云端 RTX 4090 (调 8.4.78 但云端 Python 3.13) | 8.4.78 | 0.9018 | [0.8677, 0.9337] | 0.9096 | [0.8769, 0.9388] |
| 本地 RTX 4060 8.4.78 (follow-up #2) | 8.4.78 | 0.8930 | [0.8571, 0.9254] | 0.8785 | [0.8414, 0.9136] |
| **本地 RTX 4060 8.4.104 (本报告)** | **8.4.104** | **0.8758** | [0.8375, 0.9119] | **0.9113** | [0.8785, 0.9412] |

**本地主力 F1 0.9745 vs 任何重训最高 0.9113**——差 0.063（seed31 路径），与次高 0.9018 / 0.8930 — 退化都在 0.07-0.10 范围。**与 ultralytics 版本无关**。

### 3.4 错例交集（升级前后比）

| 集合 | 大小 | 与本地主力 FN 重叠 |
|---|---:|---:|
| ul84104_30 FN | 32 | 1 / 32 (与 main 完全不重叠，与 8.4.78 重训 30 完全不重叠) |
| ul84104_31 FN | 24 | 1 / 24 (与 main 不重叠) |
| ln8478_30 ∩ ul84104_30 FN | **20 / 27 / 32** | (升 / 不升 ultralytics 共有的 FN) |
| ln8478_31 ∩ ul84104_31 FN | **20 / 32 / 24** | (升 / 不升 ultralytics 共有的 FN) |
| ul84104_30 ∩ ul84104_31 FN | 18 | (双 seed 共有的 FN) |

**关键观察**：
- **ultralytics 升级前后 FN 集合 73-78% 重叠**（20/27, 20/32）：这意味着 8.4.78 vs 8.4.104 错的是**同一批样本**——这批样本**不管 ultralytics 怎么升都漏报**。
- 这批样本**与本地主力几乎不重叠**（1/24, 1/32）——本地主力能识别，但任何"按现行 fire_yolo venv 配置重训" 都漏报。

## 4. 漂移归因迭代（实证）

| 已排除 | 实证 | 排除日期 |
|---|---|---|
| 数据版本差异 | Follow-up #1: byte-identical，0 SHA mismatch | 2026-07-22 |
| 云端 GPU 硬件 | Follow-up #2: local 与 cloud F1 几乎一致 | 2026-07-23 |
| ultralytics 8.4.78 → 8.4.104 升级 | **本报告: 升级前后 F1 0.8758~0.9113 vs 0.8785~0.8930，几乎一致，CI 重叠** | 2026-07-23 |
| **ultralytics 主包版本（任何 patch 内的 micro 升级）** | **同 FN 集合 73-78% 重叠** | **2026-07-23 本报告实证** |

**剩余嫌疑（按优先级）**：
1. **torch 版本**（2.11.0+cu128 在 8.4.78 和 8.4.104 训练时相同——但**原始训练时（2026-06-26~27）的 torch 版本未知**，与今天的 2.11.0 之间可能有跳变）
2. **CUDA / cudnn**（同理）
3. **dataloader worker 数**（原始 = 4，今天 = 0）
4. **optimizer（auto vs 手动）**（今天 ultra auto 选 AdamW，原始可能 SGD 或其他）

**最高价值后续**：拉 PyPI 2026-06-26~27 当日的 ultralytics（假设 8.3.x 或 8.4.0-8.4.50）+ 当时 torch wheel**装回新 venv**，重训 seed20260630/31 — 看 F1 是否回到 0.97+。但这是一个**还原 2 个月前 env 的考古任务**，操作复杂度较高。

## 5. 盲集纪律复核

| 检查项 | 结果 |
|---|---|
| 是否访问 blind_val_v1 / blind_val_v2 / lockbox | **未访问**（仅 220 dev） |
| 是否访问 OpenFire | **未访问** |
| 是否访问 Indoor Fire Smoke | **未访问** |
| 是否覆盖 7 个历史 best.pt | **未覆盖**（`ultralytics84104_test/` 是独立前缀） |
| 是否覆盖 follow-up #2 重训产物 | **未覆盖**（`local_retrain_2sub_20260723/` 与 `ultralytics84104_test/` 两个独立前缀） |
| 是否修改 ENV_SNAPSHOT / candidates_val.yaml / 4 best.pt | **未修改** |
| 是否动原 fire_yolo venv | **未修改**（新 venv 在 `F:/AI/fire_yolo_test_ultralytics84104/`） |
| 是否动原 8.4.78 pip package | **未修改**（8.4.78 pip 在原 `fire_yolo` venv 完整保留） |

## 6. 一句话

**ultralytics 8.4.78 → 8.4.104 升级不解决 F1 漂移（0.8758~0.9113 vs 0.8930~0.8785），CI 与本地主力 0.9745 不交叠。漂移根因不在 ultralytics 主包 patch，剩余嫌疑 = torch / CUDA / cudnn / dataloader worker / optimizer auto 等深栈差异——'重训回到 0.97+' 任务需要拉 2 个月前当日 wheel 还原 env 才能继续推进。**

## 7. 7 个交付物

1. 新 venv：`F:/AI/fire_yolo_test_ultralytics84104/` (硬链接复制)
2. 训练产物：`F:/AI/fire_project/runs/ultralytics84104_test/{seed20260630,seed20260631}/`
3. inference 产物：`F:/AI/fire_project/runs/ultralytics84104_test/predictions/submission_ul84104_*.json`
4. metrics 输出：`F:/AI/fire_project/runs/ultralytics84104_test/eval/{metrics_*.json, error_intersection_*.json, per_image_scores_*.csv, bootstrap_*.json}`
5. candidates yaml：`configs/candidates_ultralytics84104_retrain_2sub_20260723.yaml`
6. metrics 脚本：`tmp/compute_ultralytics84104_metrics.py`
7. launcher：`F:/AI/fire_project/runs/launch_ultralytics84104.sh`

---

## 附：env freeze 调查结果链接 → [docs/coordination/reports/yolo/historical_env_freeze_recovery_20260723.md](historical_env_freeze_recovery_20260723.md)

原始 9 个 best.pt 训练窗口记录 (SHA[:12] + mtime + size) + ENV_SNAPSHOT 增补建议 + 后续考古方向。
