# Follow-up #2 本地 RTX 4060 YOLO 重训（2 sub-model）执行计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> 配套设计 spec：[docs/superpowers/specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md](../specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md)

**Goal:** 在本地 RTX 4060（Python 3.11 + torch 2.11.0+cu128 + ultralytics 8.4.78）**双路并发**重训 seed=20260630 + seed=20260631 两个 sub-model（与 G3 云端同数据、同 seed、同 lr/epochs/batch），跑 220 dev F1，与 G3 云端 0.9018/0.9096 做归因对比。

**Architecture:** 4 阶段流水线 — (1) 新建本地 candidates yaml；(2) 本地双路并发长跑；(3) 220 dev 推理；(4) F1 + bootstrap CI + 三方错例交集 + §10.16。

**Tech Stack:** 本地 venv `F:\AI\fire_yolo` (Python 3.11.0 + torch 2.11.0+cu128 + ultralytics 8.4.78) + RTX 4060 8 GB + PowerShell Start-Process 双路后台。

---

## File Structure

| 文件 | 类型 | 责任 |
|---|---|---|
| `configs/candidates_local_retrain_2sub_20260723.yaml` | 新建 | 2 个 single 候选指向本地 best.pt |
| `tmp/compute_local_2sub_metrics.py` | 新建 | 复用 G3 metrics 计算 + bootstrap CI |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260630/` | 新建 | 长跑 run 目录 |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260631/` | 新建 | 长跑 run 目录 |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/` | 新建 | 220 dev 推理产物 |
| `docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md` | 新建 | 独立事实报告（含三方对比） |
| `docs/coordination/项目执行计划.md` | 修改 | 末尾加 §10.16 |

---

## Task 1: 新建本地 candidates yaml

**Files:**
- Create: `configs/candidates_local_retrain_2sub_20260723.yaml`

- [ ] **Step 1.1: 写 yaml**

完全镜像 G3 的 `configs/candidates_cloud_retrain_2sub_20260722.yaml` 结构，但 model 路径指向 `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260630/yolo11n_img640_seed20260630_lr003/weights/best.pt` 等 2 个。

- [ ] **Step 1.2: git 不 commit**（与 G3 一样的临时 yaml 模式，commit 在 Task 9 报告完成时一并）

---

## Task 2: 写 metrics 脚本

**Files:**
- Create: `tmp/compute_local_2sub_metrics.py`

- [ ] **Step 2.1: 复用 G3 的 `tmp/compute_g3_metrics.py` 模板**

输入：
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/submission_local_retrain_seed20260630_val220.json`
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/submission_local_retrain_seed20260631_val220.json`
- `data/derived/fire_yolo_val/manifest.csv` 真值
- 对照组：`F:/AI/fire_project/runs/cloud_retrain_2sub_20260722/predictions/submission_cloud_retrain_seed20260630_val220.json` 与 `..._seed20260631_val220.json`
- 对照组：本地的 4 个候选旧 submission 路径（如果存在）

输出：
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/eval/metrics_local_retrain_2sub.json`（含 F1/P/R/bootstrap CI）
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/eval/error_intersection_local_2sub.json`（三方错例交集）

- [ ] **Step 2.2: 实现 bootstrap CI（2000 resamples, seed=42）与 G3 报告 §2.3 对齐**

---

## Task 3: smoke 预检（1 epoch，验证链路）

**Files:**
- None (writes to `F:/AI/fire_project/runs/local_retrain_2sub_20260723/`)

- [ ] **Step 3.1: smoke 命令**

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'F:\AI\fire_yolo\Scripts\python.exe' -m ultralytics yolo detect train `
  --data "F:/AI/fire_project/datasets/fire_yolo/data.yaml" `
  --model "C:/Users/34756/Desktop/yolo11n.pt" `
  --project "F:/AI/fire_project/runs/local_retrain_2sub_20260723" `
  --name seed20260631_smoke `
  --epochs 1 `
  --batch 16 `
  --imgsz 640 `
  --lr0 0.003 `
  --lrf 0.01 `
  --patience 20 `
  --workers 0 `
  --device 0 `
  --exist-ok `
  --amp `
  --deterministic `
  --cos-lr `
  --seed 20260631
```

Expected: 1 epoch 跑完，best.pt 生成在 `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260631_smoke/weights/best.pt`。删除 smoke run（避免污染后续 metrics 路径）。

- [ ] **Step 3.2: 清理 smoke run**

```powershell
Remove-Item -Recurse -Force "F:\AI\fire_project\runs\local_retrain_2sub_20260723\seed20260631_smoke" -ErrorAction SilentlyContinue
```

---

## Task 4: 双路并发长跑 seed20260630 + seed20260631

**Files:**
- None (writes to `F:/AI/fire_project/runs/local_retrain_2sub_20260723/`)

- [ ] **Step 4.1: 启动 seed20260630 后台**

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$Py = 'F:\AI\fire_yolo\Scripts\python.exe'
$Project = 'F:/AI/fire_project/runs/local_retrain_2sub_20260723'

Start-Process -FilePath $Py -ArgumentList @(
  '-m','ultralytics','yolo','detect','train',
  '--data=F:/AI/fire_project/datasets/fire_yolo/data.yaml',
  '--model=C:/Users/34756/Desktop/yolo11n.pt',
  "--project=$Project",
  '--name=seed20260630',
  '--epochs=80',
  '--batch=16',
  '--imgsz=640',
  '--lr0=0.003',
  '--lrf=0.01',
  '--patience=20',
  '--workers=0',
  '--device=0',
  '--exist-ok',
  '--amp',
  '--deterministic',
  '--cos-lr',
  '--seed=20260630'
) -RedirectStandardOutput "$Project/seed20260630_train.log" -RedirectStandardError "$Project/seed20260630_train.err" -PassThru | ForEach-Object { "$($_.Id)" | Out-File -Encoding utf8 "$Project/seed20260630.pid" }
```

- [ ] **Step 4.2: 等待 ~30 秒后启动 seed20260631 后台（错峰避免 GPU 同时初始化卡死）**

```powershell
Start-Sleep -Seconds 30
Start-Process -FilePath $Py -ArgumentList @(
  ...
  '--name=seed20260631',
  ...
  '--seed=20260631'
) -RedirectStandardOutput "$Project/seed20260631_train.log" -RedirectStandardError "$Project/seed20260631_train.err" -PassThru | ForEach-Object { "$($_.Id)" | Out-File -Encoding utf8 "$Project/seed20260631.pid" }
```

- [ ] **Step 4.3: 每 ~5 分钟巡检**

```powershell
Get-Process python -ErrorAction SilentlyContinue | Format-Table Id, CPU, WS, StartTime -AutoSize
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv
```

Expected: 2 个 python 进程在跑，GPU memory 各 ~2-3 GB，utilization 在波动。

若 GPU 温度 > 85°C 或 memory.used > 7.5 GB (RTX 4060 8GB 上限 95%) → 中断次新进程降级为单路。

- [ ] **Step 4.4: 等待两路都完成**

Expected: 各自 `weights/best.pt` 生成。两路 wall clock 双路并发 ~35 min。

判断完成：
- 看 `args.yaml` + `weights/last.pt` 修改时间 + `results.csv` 80 epoch 都到 + python 进程退出。

- [ ] **Step 4.5: SHA-256 双侧校验（本地对比 G3 已下载的 best.pt）**

```powershell
Get-FileHash "F:\AI\fire_project\runs\local_retrain_2sub_20260723\seed20260630\weights\best.pt" -Algorithm SHA256
Get-FileHash "F:\AI\fire_project\runs\cloud_retrain_2sub_20260722\seed20260630\weights\best.pt" -Algorithm SHA256
Get-FileHash "F:\AI\fire_project\runs\local_retrain_2sub_20260723\seed20260631\weights\best.pt" -Algorithm SHA256
Get-FileHash "F:\AI\fire_project\runs\cloud_retrain_2sub_20260722\seed20260631\weights\best.pt" -Algorithm SHA256
```

Expected: 4 个 SHA 都不同（跨设备/库漂移），事实记录到报告。

---

## Task 5: 220 dev 推理

**Files:**
- None (writes to `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/`)

- [ ] **Step 5.1: 跑 predict_submit_factory**

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'F:\AI\fire_yolo\Scripts\python.exe' 'C:\Users\34756\Desktop\人工智能挑战赛\scripts\predict_submit_factory.py' `
  --candidates 'C:\Users\34756\Desktop\人工智能挑战赛\configs\candidates_local_retrain_2sub_20260723.yaml' `
  --images-dir 'F:/AI/fire_project/datasets/fire_yolo/images/val' `
  --output-dir 'F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions'
```

Expected: 2 个 submission JSON：
- `submission_local_retrain_seed20260630_val220.json`
- `submission_local_retrain_seed20260631_val220.json`

每个含 220 个预测键。文件存在性已通过 assert_not_blind_path（factory.py 内置）。

---

## Task 6: 算 metrics + 三方错例交集

**Files:**
- Run: `tmp/compute_local_2sub_metrics.py`

- [ ] **Step 6.1: 跑 metrics 脚本**

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'F:\AI\fire_yolo\Scripts\python.exe' 'C:\Users\34756\Desktop\人工智能挑战赛\tmp\compute_local_2sub_metrics.py'
```

Expected: 2 个 JSON 输出：
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/eval/metrics_local_retrain_2sub.json`
- `F:/AI/fire_project/runs/local_retrain_2sub_20260723/eval/error_intersection_local_2sub.json`

- [ ] **Step 6.2: 字段确认**

`metrics_local_retrain_2sub.json` 包含：
```json
{
  "local_retrain_seed20260630": {"tp": ..., "fp": ..., "fn": ..., "tn": ..., "precision": ..., "recall": ..., "f1": ..., "f1_95ci": [...], "precision_95ci": [...], "recall_95ci": [...]},
  "local_retrain_seed20260631": {...}
}
```

---

## Task 7: 写事实报告

**Files:**
- Create: `docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md`

报告章节与 G3 对齐，但补 1 节"三方对比"：

1. 一句话结论
2. 关键事实表（best.pt SHA、训练参数、超时、wall clock、mAP50 等）
3. 与 G3 + 本地主力对比 220 dev F1（**核心归因表**）
4. 错例结构（三方交集：本地 vs 本地主力 vs G3 云端）
5. 盲集纪律复核
6. 不做事项
7. 漂移归因（如果 F1 漂移方向明确则写）
8. 一句话状态

- [ ] **Step 7.1: 报告 commitment**

git commit 把 spec + plan + yaml + 报告 + metrics 脚本一并 commit（分多个小 commit 也可）。

---

## Task 8: 计划书 §10.16

**Files:**
- Modify: `docs/coordination/项目执行计划.md`

- [ ] **Step 8.1: 在文件末尾加 §10.16**

```markdown
## §10.16 Follow-up #2 本地 RTX 4060 重训（2026-07-23 追加）

> 报告：[docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md](../../coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md)
> 设计 spec：[docs/superpowers/specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md](../specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md)
> 执行计划：本文。

### 16.1 任务
本地 RTX 4060 双路并发重训 seed=20260630 + seed=20260631 ...

### 16.2 关键事实
[具体数字]
```

- [ ] **Step 8.2: git commit**

小 commit，commit message: `docs(plan): §10.16 follow-up #2 local retrain fact record`

---

## Task 9: 最终 commit 链

- [ ] **Step 9.1: commit candidates yaml + spec + plan + tmp metrics 脚本**

```bash
git add configs/candidates_local_retrain_2sub_20260723.yaml \
        docs/superpowers/specs/2026-07-23-followup2-local-yolo-retrain-2sub-design.md \
        docs/superpowers/plans/2026-07-23-followup2-local-yolo-retrain-2sub.md \
        tmp/compute_local_2sub_metrics.py
git commit -m "feat: follow-up #2 local RTX 4060 retrain 2-sub-model design + plan + scripts"
```

- [ ] **Step 9.2: 单独 commit 报告**

```bash
git add docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md
git commit -m "feat: follow-up #2 local retrain 2-sub-model fact report"
```

- [ ] **Step 9.3: 单独 commit §10.16**

```bash
git add docs/coordination/项目执行计划.md
git commit -m "docs(plan): §10.16 follow-up #2 local retrain fact record"
```

---

## 一句话总览

**Follow-up #2 = 本地 RTX 4060 双路并发重训 2 sub-model + 220 dev F1 + 三方对比归因，5 个交付物 = yaml + spec + plan + metrics 脚本 + 报告 + §10.16。**
