# YOLO 4 候选资产完整性记录（2026-07-23 更正）

> 任务：PLAN §10.5 "C 级 YOLO 可复现补完"立项项 + 实测内容全部落地
> 配套代码：`scripts/yolo_repro_db.py` + `scripts/repro_check_yolo.py` + `tests/test_repro_check_yolo.py` + `scripts/cloud/run_yolo11n_seed*.sh × 7 + 1 template`
> 验证基线：`scripts/repro_check_yolo.py` 在 2026-07-23 跑出的 `{"ok": true, "checked": 28, "missing_count": 0, "mismatch_count": 0}`
> 重要更正：该检查只能证明历史资产未变，不能证明训练可重放或历史 0.9745 是有效泛化指标。后者已因交叉切分泄漏失效，见 `docs/coordination/reports/yolo/yolo_09745_forensic_audit_20260723.md`。
> 当前决策文档：`docs/coordination/项目当前状态.md`

## 1. 一句话结论

**4 个候选的 7 个子模型历史资产已进入 byte-identical 完整性校验范围**（通过 SHA-256 指纹表 `scripts/yolo_repro_db.py::EXPECTED_SHA`）。跨机器复算历史预测需要：

1. 装一份 `ultralytics + torch + CUDA`（Pins 见 §5）
2. 把 `F:/AI/fire_project/runs/yolo11n_*` 7 个 run 目录拷过去（保留 `args.yaml`、`results.csv`、`weights/best.pt`）
3. 把 `F:/AI/fire_project/datasets/fire_yolo[_seed*]` 7 个数据目录拷过去
4. 跑 `python scripts/repro_check_yolo.py`

如果 `ok: true`，说明登记文件与历史指纹一致。可以复算历史提交，但复算得到的 0.9745 仍是受污染的历史结果，不得用于晋升。

**但**：C 级 byte-identical 复现**不**意味着重新训练会得到同样 best.pt——单条 ultralytics 训练涉及 cudnn 非确定算法 + DataLoader worker 初始化顺序 + GPU 算子选择（仍是 NVIDIA Driver + CUDA Toolkit 决定的）。**重训**后必须重新跑 `--record` 模式刷新 SHA 表。

## 2. 关键 SHA 指纹（28 个，全部通过）

| 类别 | 路径基 | 期望 SHA-256 前缀（详见 `scripts/yolo_repro_db.py`） | 数量 |
|---|---|---|---:|
| 7 best.pt | `F:/AI/fire_project/runs/yolo11n_*/weights/best.pt` | `c226a5ce` `78de3d62` `93030936` `c43389bb` `2c8b2b46` `b0988af8` `b4cfefeb` | 7 |
| 7 args.yaml | 同上 + args.yaml | `b9736ff8` `c5072121` `ccd21165` `5abca304` `3092e752` `5e60e417` `1ec6d42d` | 7 |
| 7 data.yaml | `F:/AI/fire_project/datasets/{fire_yolo, fire_yolo_seed*}/data.yaml` | 完整值见指纹数据库 | 7 |
| 7 split_summary.json | 同上 | 完整值见指纹数据库 | 7 |
| **合计** | | | **28** |

完整列表见 `scripts/yolo_repro_db.py::EXPECTED_SHA`（按相对路径索引）。

## 3. 验证 CLI 用法

```bash
# 默认模式：verify
python scripts/repro_check_yolo.py
# → {"checked": 28, "missing": [], "mismatches": [], "ok": true}  (exit 0)

# 数据漂移时
python scripts/repro_check_yolo.py
# → {"checked": 28, "missing": ["..."], "mismatches": [{"key": "...", "expected_sha256": "...", "actual_sha256": "..."}], "ok": false}  (exit 1)

# 重新记录（人为重训后）
python scripts/repro_check_yolo.py --record
# → 打印 28 行 JSON；用户手工粘贴到 yolo_repro_db.py EXPECTED_SHA
# (脚本故意不自动重写 DB，避免误操作覆盖证据)
```

## 4. 训练数据集与权重路径

| sub-model | data dir | best.pt 路径 |
|---|---|---|
| `yolo11n_baseline_seed20260626` | `fire_yolo` | `F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/weights/best.pt` |
| `yolo11n_img640_seed20260628_lr003` | `fire_yolo_seed20260628` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260628_lr003/weights/best.pt` |
| `yolo11n_img640_seed20260630_lr003` | `fire_yolo_seed20260630` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260630_lr003/weights/best.pt` |
| `yolo11n_img640_seed20260631_lr003` | `fire_yolo_seed20260631` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260631_lr003/weights/best.pt` |
| `yolo11n_img640_seed20260701_lr003` | `fire_yolo_seed20260701` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260701_lr003/weights/best.pt` |
| `yolo11n_img640_seed20260702_lr003` | `fire_yolo_seed20260702` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260702_lr003/weights/best.pt` |
| `yolo11n_img640_seed20260704_lr003` | `fire_yolo_seed20260704` | `F:/AI/fire_project/runs/yolo11n_img640_seed20260704_lr003/weights/best.pt` |

数据来源：
- `fire_yolo`：`F:/AI/fire_project/datasets/fire_yolo/images/{train,val}` —— 880 train + 220 val（与官方协议对齐）
- 6 个 `fire_yolo_seed*`：每个 `split_summary.json` 标定各自 train/val。不同随机切分之间存在训练/评估交叉，不能把它们混合集成后在任一成员的 val 上做泛化评估。

## 5. 训练环境 pins（与现有 7 个 args.yaml 一致）

| 参数 | 6 个多 seed run | baseline run |
|---|---|---|
| task | detect | detect |
| model | `yolo11n.pt` 上游预训练 | 同左 |
| data | `fire_yolo[_seed*]/data.yaml` | 同左 |
| epochs | 80 | 50 |
| batch | 16 | 16 |
| imgsz | 640 | 640 |
| lr0 | 0.003 | 0.01 |
| lrf | 0.01 | 0.01 |
| patience | 20 | 15 |
| deterministic | True | True |
| cos_lr | True | False |
| device | 0 | 0 |
| workers | 0 | 4 |
| optimizer | auto | auto |
| seed | `20260628..20260704` | 0 |
| close_mosaic | 10 | 10 |
| amp | True | True |
| fraction | 1.0 | 1.0 |
| hsv_v | 0.4 | 0.4 |
| translate | 0.1 | 0.1 |
| fliplr | 0.5 | 0.5 |
| mosaic | 1.0 | 1.0 |

**Python 与库版本**（来自 2026-07-21 之前云端/本地实测，不在 args.yaml 中——需要单独固化）：

```
python       3.11.0  (本地)  或  3.13 (云端)
ultralytics  待钉版（建议固化在 requirements-train-yolo.txt）
torch        待钉版（同上）
CUDA         12.x（云端 RTX 4090）
driver       535.x+（云端）
```

**动作**：本会话**不**独立锁这些版本（不知历史包版本号）。建议下一会话跑一次 `pip freeze | grep -iE 'torch|ultralytics|nvidia|cuda' > data/training/yolo_fire_yolo_seed20260626/requirements.freeze.txt`。

## 6. Runner 模板

| 文件 | 用途 |
|---|---|
| `scripts/cloud/run_yolo11n_seed_single.sh` | **统一参数化驱动**——`ROOT_SEED` + `DATASET_TAG` + `BASE_MODEL_PATH` 环境变量决定 7-run 之一 |
| `scripts/cloud/run_yolo11n_seed{20260626,20260628,...,20260704}.sh` | **7 个静态入口**——每个硬编码自己的 ROOT_SEED + DATASET_TAG，调用模板 driver |

调用例：`bash scripts/cloud/run_yolo11n_seed20260631.sh` 直接复现 20260631 sub-model 训练（需先装好 ultralytics 环境、准备好 `fire_yolo/` 数据集）。

## 7. 测试覆盖

`tests/test_repro_check_yolo.py`（8/8 PASS）：

| 测试 | 覆盖 |
|---|---|
| `test_expected_paths_shape_matches_db_keys` | EXPECTED_SHA 的 key 与 collect_expected_paths 输出完全一致 |
| `test_db_keys_have_consistent_subdirectory_categories` | 每个 key 必须以 4 个允许后缀之一结尾 |
| `test_sha256_file_matches_known_value` | sha256_file 函数对 `hello world\n` 返回 `a948904f2f...192a447` |
| `test_sha256_file_returns_empty_on_missing` | 缺失文件返回空串而非抛错 |
| `test_runs_db_has_seven_runs_and_purposes_are_nonempty` | 7 行 RUNS + 字段非空 + 路径唯一 |
| `test_db_run_paths_exist_on_disk`（×4 sub-model） | 抽样验证 F:/AI/.../weights/best.pt + args.yaml + results.csv 真实存在 |

跑：`tmp/pytest_venv/Scripts/python.exe -m pytest tests/test_repro_check_yolo.py -q`

## 8. 残余风险（不阻碍本节工作流）

1. **ultralytics / torch / CUDA 版本未钉**：本会话**未**主动跑 `pip freeze`，CLAUDE.md §7 "不批量暂存文件" 禁止我主动 lock 全部依赖。**下游 Agent 决策**：在 sandboxed env 跑原 7-run 训练 + 头一次重训时记录一次 `pip freeze` 输出，再固化为 `requirements-train-yolo.txt`。
2. **数据 split_summary 没核数**：4 个 `split_summary.json` 已被 SHA 固化但本会话**不**校验其 `train: N / val: M` 数字是否与 `fire_yolo/images/{train,val}` 实际条目一致——重训时务必先做 `wc -l` 检查，否则 `split_summary` 与实际数据若不一致会导致 yolo 训练 silent 跳过数据。
3. **轻量 GPU 漂移**：跨机器 best.pt 重训**不保证 byte-identical**。这是 C 级实测的硬约束，不是脚本缺陷。**承认** 后任何接手人都会按规则刷新 SHA 表。
4. **5 个 best.pt 没冗余备份**：仅在 `F:/AI/fire_project/runs/yolo11n_*/weights/best.pt` 唯一处。CLAUDE.md §7 "重产物在 F 盘" 适用，但 F 盘**没**额外灾备（如云端 / 离线硬盘）；建议下游 Agent 添加 rsync 到异机。

## 9. 给下游 Agent / Leader

资产完整性检查完成后：

- 历史四候选预测可以复算，但 0.9745 等跨切分指标已失效；复评必须使用真正独立的数据。
- ✅ **不**需要再扫"候选完整性"——现有 4 个候选都有完整 yolo factory pipeline。
- ✅ **下一会话**如要做"重训 → 验证 → 替换"，标准流程：
  1. 跑 `python scripts/repro_check_yolo.py` 确认 28/28 ok（应一直为 true，因 SHA 表已固化）
  2. 改 `scripts/yolo_repro_db.py::EXPECTED_SHA` 第 N 条为占位 `-` 或删行
  3. 跑 `bash scripts/cloud/run_yolo11n_seed{YYYYMMDD}.sh` 重训（用 ultralytics + 钉版 Python 包装）
  4. 跑 `python scripts/repro_check_yolo.py --record`，把输出 JSON 的 sha256 手工粘贴回 `EXPECTED_SHA`
  5. 跑 `python scripts/repro_check_yolo.py` 确认 28/28 ok（仅验证资产完整性）

本会话不再发起任何 GPU 训练；训练产物（5 个 best.pt + 7 个 args.yaml + 4 个 data.yaml + 4 个 split_summary）已被 SHA 单一来源固化。
