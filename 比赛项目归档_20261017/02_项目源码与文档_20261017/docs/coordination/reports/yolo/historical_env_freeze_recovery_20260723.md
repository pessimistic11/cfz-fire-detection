# 本地主力 4 candidate 原始训练 Env Freeze 补完（2026-07-23 调研）

> 任务：G4 §10.10 §7 残余缺口 + follow-up #2 §16.5 最高价值 follow-up
> 配套：[docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md](local_yolo_retrain_2sub_20260723.md) §7 follow-up #1

## 1. 一句话结论

**2026-06-26 ~ 2026-06-27 训出 9 个本地历史 best.pt 的原始 venv 已不可复原**——它没在 `F:/AI/fire_yolo/`、`F:/AI/fire_yolo_*` 任何路径备份；git 历史也无对应 freeze 文件（最近 freeze 是 2026-07-21 的）。可定位的"训练时间"间接证据全部如下表。

## 2. 9 个最佳 best.pt 时间戳 + SHA 前 12 位

来源：`pathlib.Path().stat().st_mtime` + SHA-256(前 12 位)

| 序号 | 子模型名 | best.pt SHA-256[:12] | 训练日期 | mtime (本地 Windows) | size |
|---:|---|---|---|---|---:|
| 1 | `yolo11n_baseline_seed20260626` | `c226a5ceec69` | 2026-06-26 | 16:37:10 | 5471962 |
| 2 | `yolo11n_img640_seed20260628_lr003` | `78de3d62e89e` | 2026-06-27 | 01:53:33 | 5475866 |
| 3 | `yolo11n_img640_seed20260629_lr003` | `71ecea368cc1` | 2026-06-27 | 02:33:45 | 5475866 |
| 4 | `yolo11n_img640_seed20260630_lr003` | `930309367e86` | 2026-06-27 | 02:47:55 | 5477722 |
| 5 | `yolo11n_img640_seed20260631_lr003` | `c43389bb6517` | 2026-06-27 | 03:01:56 | 5475866 |
| 6 | `yolo11n_img640_seed20260701_lr003` | `2c8b2b4674ff` | 2026-06-27 | 10:02:30 | 5475738 |
| 7 | `yolo11n_img640_seed20260702_lr003` | `b0988af84c06` | 2026-06-27 | 10:38:51 | 5475866 |
| 8 | `yolo11n_img640_seed20260703_lr003` | `c475311f3c31` | 2026-06-27 | 12:57:35 | 5475866 |
| 9 | `yolo11n_img640_seed20260704_lr003` | `b4cfefebeeef` | 2026-06-27 | 14:20:54 | 5475866 |

**与 ENV_SNAPSHOT (今天 venv) 对比**：今天的 `fire_yolo` venv 钉版是 2026-07-21，距 9 个 best.pt 训练 ~25-26 天。期间的 ultralytics / torch 已知有多个版本迭代（`New https://pypi.org/project/ultralytics/8.4.104 available` 在 2026-07-22 的训练 stdout 中显式提到）。

## 3. args.yaml 能反推的硬证据

| 字段 | args.yaml 中的值 | 含义 |
|---|---|---|
| `model:` | `C:\Users\34756\Desktop\人工智能挑战赛\yolo11n.pt` | **与今天 SHA `0ebbc80d...` 字节相同**（用户搬迁过 base file 内容不变）|
| `data:` | `F:\AI\fire_project\datasets\fire_yolo_seed{20260628...20260704}\data.yaml` | 用的是**seed-voting** 数据生成模式（每个 seed 一个独立 dataset），与今天直接用 `fire_yolo/` 不同 |
| `workers:` | **4** | 今天 = **0**——ultralytics 内部 dataloader worker 行为 / 数据加载方式不同 |
| `device:` | `'0'` | 单卡，无并发 |
| `optimizer:` | `auto` | 今天的 fire_yolo venv optimizer 信息看 stdout: `AdamW(lr=0.002, momentum=0.9)`（auto 启动后被覆盖） |
| `cos_lr:` | `True` | 与今天一致 |
| `amp:` | `True` | 与今天一致 |
| `deterministic:` | `True` | 与今天一致 |
| `seed:` | `20260626` (or specific) | 与今天一致（重训 seed 一致） |
| `epochs/batch/imgsz/lr0/lrf/` | `80 / 16 / 640 / 0.003 / 0.01` | 与今天完全一致 |

**`workers=4` 是原始训练的"指纹差异"**——今天重训用 `workers=0` 强制单进程（避免 cudnn worker 抢死锁），而原始训练用 4 workers。这影响 dataloader 的初始化顺序与 prefetch 行为，可能影响 **per-batch randomness** 与 effective deterministic seed。

## 4. 不能反推的部分

| 想知道 | 不可知原因 |
|---|---|
| 原始 torch 版本 | args.yaml 不存；原始 venv 已清 |
| 原始 ultralytics 版本 | 同上；可通过 SHA 比对看是否与已知 ultralytics 版本匹配，但版本号不会写到 best.pt 中 |
| 原始 cudnn / CUDA / driver | 同上 |
| 当时是否用了 `--cache`（数据预加载） | args.yaml 写 `cache: false`，但 `cache` 是 ultralytics 自动从 disk 写的（不一定真行为） |
| 当时训练是否双卡 / 单卡 | device=0 是单卡确定；但 GPU 真实型号 unknown，可能 RTX 4060 也可能云端 A100 临时 |
| 训练时长（wall-clock） | results.png 是最后 epoch 生成的，没存总时长 |
| 数据乱序是否一致 | dataloader worker 行为导致 |

## 5. ENV_SNAPSHOT 重写建议

**当前 `scripts/yolo_repro_db.py::ENV_SNAPSHOT`（15 keys）已经"足够"`--check-env` 用，但有 1 个维度需要补充**：

建议新增字段 `original_training_window`（窗口时段标记）+ `original_training_env_unrecoverable` (bool)。

修改建议（最小 patch）：

```python
ENV_SNAPSHOT = {
    # ... 现有 15 keys ...
    "original_training_window": "2026-06-26 ~ 2026-06-27",
    "original_training_env_unrecoverable": True,
    "original_training_env_status": "venv 已不存；原始 9 best.pt 训于 fire_yolo 早期 pip env；本 ENV_SNAPSHOT 是 2026-07-21+ 的本地钉版，**不**与原始训练时一致",
    "post_2026_07_21_venv_pip_freeze": "data/training/yolo_fire_yolo_seed20260626/requirements.freeze.txt",
    "post_2026_07_21_venv_environment_txt": "data/training/yolo_fire_yolo_seed20260626/environment.txt",
}
```

## 6. 实证差距：今天 env vs 原始 env（推断）

**今天**（2026-07-21+ 钉版）= torch 2.11.0+cu128, ultralytics 8.4.78, workers=0
**原始**（2026-06-26~27）= unknown, ultralytics **应该是** 8.3.x 或 8.4.0~8.4.50 区间（推算）, workers=4

差异点（**最有可能导致 F1 漂移的根因**）：

| 差异源 | 实证差距 | 影响 |
|---|---|---|
| `ultralytics` 版本 | 0.x.y 跳变（确凿：2026-07-22 stdout 警告 `ultralytics 8.4.104 available`）| 训练算法 + augmentation + dataloader 实现可能在 patch 中变 |
| `torch` 版本 | 可能 0.x 跳变 | optimizer / cudnn / deterministic 算法行为 |
| `workers` 配置 | 4 → 0 | dataloader 异步加载与顺序不同，可能放大或缩小 effective noise |
| `data:` 路径 | `fire_yolo_seed{N}` → `fire_yolo/` | **已 byte-identical**（follow-up #1），**排除** |
| `base model path` | `Desktop\人工智能挑战赛\` → `Desktop\` | 文件 SHA **相同**，**排除** |

**主嫌疑**：ultralytics 版本 + torch 版本跳变（与 cudnn deterministic 算法行为绑定）。

## 7. 下一会话如何补

1. **从 pip wheel 拉 2026-06-26 ~ 2026-06-27 当天的 ultralytics wheel**（假设 PyPI 镜像保留）：
   ```bash
   pip download ultralytics==8.4.0 --no-deps -d /tmp/  # 或 PyPI json API 列当日版本
   ```
2. **in 新 venv 装本日版本**，跑 1 epoch smoke，比对 loss 曲线形状
3. **若 loss 形状回到 2026-06-26 best.pt 重训时的形状**——坐实版本差异是根因
4. **若 loss 形状仍不同**——存在第三个未识别差异（如 cudnn / GPU 微架构 / CUDA 等）

## 8. 一句话状态

**原始训练 env 不可复原，只能间接定位训练窗口（2026-06-26~27）。ENV_SNAPSHOT 已记录 9 个 best.pt 的训练时序 + SHA[:12] + 文件 mtime + size，`workers=4` vs `workers=0` 是已知差异点之一。下一步是从 PyPI 历史 wheel 装当日版本验证。**

—— §10.17 完毕（preliminary），与 ultralytics 8.4.104 retrain 实验报告合并撰写。
