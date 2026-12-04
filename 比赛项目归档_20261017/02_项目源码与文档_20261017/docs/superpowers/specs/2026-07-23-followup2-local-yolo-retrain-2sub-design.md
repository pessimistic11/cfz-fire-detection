# Follow-up #2 本地 RTX 4060 YOLO 重训（2 sub-model）设计 Spec

> 日期：2026-07-23
> 触发：本会话由 `/goal 在今晚自主完成全部本地重训工作`（用户授权）触发
> 配套 G3 报告：[docs/coordination/reports/yolo/cloud_yolo_retrain_2sub_20260722.md](../../coordination/reports/yolo/cloud_yolo_retrain_2sub_20260722.md) §6 follow-up #2
> 配套 Follow-up #1 闭环：[docs/coordination/reports/yolo/followup1_data_version_comparison_20260722.md](../../coordination/reports/yolo/followup1_data_version_comparison_20260722.md)

## 1. 一句话

在本地 RTX 4060 + Python 3.11.0 + torch 2.11.0+cu128 + ultralytics 8.4.78 上**双路并发**重跑 seed=20260630 + seed=20260631 两个 sub-model（用同一 `fire_yolo` 数据集，同 220 dev 验证），对比 G3 云端 F1=0.9018/0.9096 与本地主力 F1=0.9745 三者，**输出纯事实报告**，不升级 G2、不动本地 4 个候选、`EXPECTED_SHA`、`candidates_val.yaml`。

## 2. 范围与非范围

### 范围内

1. **本地双路并发** 跑两个 sub-model 训练：
   - `RUN_TAG=local_retrain_20260723 ROOT_SEED=20260630 DATASET_TAG=fire_yolo` 跑 yolo detect train
   - `RUN_TAG=local_retrain_20260723 ROOT_SEED=20260631 DATASET_TAG=fire_yolo` 跑 yolo detect train
2. 训练产物保留在 `F:/AI/fire_project/runs/local_retrain_2sub_20260723/`（不与 G3 `cloud_retrain_2sub_20260722/` 冲突）
3. 用本地 `scripts/predict_submit_factory.py --candidates <本地 yaml>` 跑 220 dev 推理，输出 2 个 submission JSON
4. 用 `data/derived/fire_yolo_val/manifest.csv` 真值计算 F1/P/R/混淆矩阵 + bootstrap 95% CI
5. 计算**三组错例交集表**：
   - 本地 vs 本地主力 (risk_aware_slicecomp_conf014)
   - 本地 vs 云端 (cross GPU)
   - 三方共同 FN/FP
6. 输出独立报告 `docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md` + 在 `docs/coordination/项目执行计划.md` 末尾加 §10.16
7. **漂移归因**（仅在事实层）:
   - 若本地 F1 ≈ 0.97 → 云端 F1 ≈ 0.90 是**云端 GPU + 训练栈**导致
   - 若本地 F1 ≈ 0.90 → 云端 F1 ≈ 0.90 是**推理栈**  / 数据 的问题（已被 follow-up #1 排除数据）
   - 若本地 F1 ≈ 中间 → 漂移是双因素叠加

### 范围外

- **不**升级到 G2（7 sub-model 全量重训）
- **不**改本地 `F:/AI/fire_project/runs/yolo11n_baseline_seed20260626` 等 7 个历史 best.pt
- **不**改 `scripts/yolo_repro_db.py::EXPECTED_SHA`（byte-identical 表是历史锁定）
- **不**改 `configs/candidates_val.yaml`（本地 4 候选主表）
- **不**调整训练参数（epochs=80 / lr0=0.003 / batch=16 / imgsz=640）— 与 G3 / 与本地历史一致
- **不**做 Indoor 混训
- **不**重新生成 data.yaml（本地 `F:/AI/fire_project/datasets/fire_yolo/data.yaml` 已就位）
- **不**调 conf_threshold / 融合权重（CLAUDE.md §6 防污染）
- **不**访问 lockbox / blind_val_v1 / blind_val_v2 / OpenFire / Indoor（CLAUDE.md §11）

## 3. 架构与数据流

```
[本地 Windows RTX 4060 — fire_yolo venv]
                                                                       
predict_submit_factory.py  <── 220 dev manifest ── F:/AI/.../fire_yolo_val/manifest.csv
        │                                                          
        ▼                                                          
F:/AI/fire_project/runs/                                            
  local_retrain_2sub_                                               
  20260723/                                                         
  ├─ seed20260630/                                                  
  │   ├─ weights/best.pt  ← yolo detect train (in-process)          
  │   ├─ args.yaml                                                     
  │   ├─ results.csv                                                  
  │   └─ submission_val220.json                                      
  ├─ seed20260631/                                                  
  │   ├─ weights/best.pt                                               
  │   ├─ args.yaml                                                     
  │   ├─ results.csv                                                  
  │   └─ submission_val220.json                                      
  └─ predictions/                                                      
                                                                       
submission_val220.json × 2  +  manifest.csv                           
            │                                                          
            ▼                                                          
    F1/P/R  +  bootstrap CI  (2000 resamples, seed=42)                
            │                                                          
            ▼                                                          
    错例交集三元表 + 与 G3 §3 对比                                      
            │                                                          
            ▼                                                          
    docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md 报告
```

## 4. 关键接口

### 4.1 临时 candidates yaml

新写 `configs/candidates_local_retrain_2sub_20260723.yaml`，结构与 G3 的 `candidates_cloud_retrain_2sub_20260722.yaml` 对称，但只指向本机重训的 best.pt：

```yaml
images_dir: F:/AI/fire_project/datasets/fire_yolo/images/val
output_dir: F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions
device: "0"
expected_count: 220

candidates:
  - name: local_retrain_seed20260630
    mode: single
    threshold: 0.18
    tag: followup2_local_retrain
    purpose: followup2_drift_attribution
    version: v1
    data_version: fire_yolo
    model: F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260630/yolo11n_img640_seed20260630_lr003/weights/best.pt

  - name: local_retrain_seed20260631
    mode: single
    threshold: 0.18
    tag: followup2_local_retrain
    purpose: followup2_drift_attribution
    version: v1
    data_version: fire_yolo
    model: F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260631/yolo11n_img640_seed20260631_lr003/weights/best.pt
```

### 4.2 训练调用（双路并发，逐路后台）

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$Py = 'F:\AI\fire_yolo\Scripts\python.exe'
$Project = 'F:/AI/fire_project/runs/local_retrain_2sub_20260723'
$DataYaml = 'F:/AI/fire_project/datasets/fire_yolo/data.yaml'

# seed20260630（后台，PID 记录）
Start-Process -FilePath $Py -ArgumentList @(
  '-m','ultralytics','yolo','detect','train',
  "--data=$DataYaml",
  "--model=C:/Users/34756/Desktop/yolo11n.pt",
  "--project=$Project",
  "--name=seed20260630",
  "--epochs=80",
  "--batch=16",
  "--imgsz=640",
  "--lr0=0.003",
  "--lrf=0.01",
  "--patience=20",
  "--workers=0",
  "--device=0",
  "--exist-ok",
  "--amp",
  "--deterministic",
  "--cos-lr",
  "--seed=20260630"
) -RedirectStandardOutput "$Project/seed20260630_train.log" -RedirectStandardError "$Project/seed20260630_train.err" -PassThru | Tee-Object -FilePath "$Project/seed20260630.pid"

# seed20260631（后台，PID 记录）
Start-Process ... --seed=20260631 ... --name=seed20260631 ...
```

### 4.3 重训后推理脚本调用

```powershell
& $Py 'C:\Users\34756\Desktop\人工智能挑战赛\scripts\predict_submit_factory.py' `
  --candidates 'C:\Users\34756\Desktop\人工智能挑战赛\configs\candidates_local_retrain_2sub_20260723.yaml' `
  --images-dir 'F:/AI/fire_project/datasets/fire_yolo/images/val' `
  --output-dir 'F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions'
```

### 4.4 F1 计算脚本（复用 followup 1 的 tmp/compute_g3_metrics.py 模式）

复用 `tmp/compute_g3_metrics.py`，改名 `tmp/compute_local_2sub_metrics.py`，输入：
- `predictions/submission_local_retrain_seed20260630_val220.json`
- `predictions/submission_local_retrain_seed20260631_val220.json`
- `data/derived/fire_yolo_val/manifest.csv`（真值）

输出：
- `metrics_local_retrain_2sub.json`（含 F1/P/R/bootstrap CI）
- `error_intersection_local_2sub.json`（三方错例交集：本地 vs 本地主力 vs G3 云端）

## 5. 任务分解

| Task | 内容 | GPU | 预计时长 |
|---:|---|---|---|
| 1 | 新建 `configs/candidates_local_retrain_2sub_20260723.yaml` | 否 | 2 min |
| 2 | smoke：跑 1 epoch 验证链路（seed=20260631，预热 ultralytics + 路径 + cmd） | 是（短） | ~1 min |
| 3 | 写 `tmp/compute_local_2sub_metrics.py` | 否 | 5 min |
| 4 | **本地并发双路长跑**（80 epoch × 2，单路 ~25 min、双路并发 ~40 min） | 是（长） | ~40 min |
| 5 | 推理 220 dev × 2 候选 → 2 个 submission JSON | 是（短） | 5 min |
| 6 | SHA-256 best.pt + args.yaml 双侧校验 | 否 | 2 min |
| 7 | metrics.json + error_intersection.json（含 bootstrap CI） | 否 | 3 min |
| 8 | 三方对比表（本地 vs 云端 vs 本地主力） | 否 | 5 min |
| 9 | 写 `local_yolo_retrain_2sub_20260723.md` 报告 + §10.16 计划书末尾 + commit | 否 | 20 min |

**总预计**：~1.5 h（其中 50 min GPU）

## 6. 异常处理

| 场景 | 处理 |
|---|---|
| 任何一路 OOM（RTX 4060 8 GB） | 中断该路；切回单路串行；事实记录 |
| GPU 温度 > 85°C | 中断 + 暂停 5 min + 单路串行继续 |
| 双路并发导致单路 wall time 显著劣化（>2×单路） | 切回单路串行 |
| 推理失败 / submission 损坏 | 不重跑，事实记录 |
| 任何 best.pt 报错 / SHA 验证不通过 | 不重训，事实记录 |

## 7. 测试 / 验收

### 7.1 产物存在性

| 文件 | 必须存在 |
|---|:---:|
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260630/weights/best.pt` | ✅ |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260631/weights/best.pt` | ✅ |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260630/args.yaml` | ✅ |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/seed20260631/args.yaml` | ✅ |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/submission_local_retrain_seed20260630_val220.json` | ✅ |
| `F:/AI/fire_project/runs/local_retrain_2sub_20260723/predictions/submission_local_retrain_seed20260631_val220.json` | ✅ |
| `docs/coordination/reports/yolo/local_yolo_retrain_2sub_20260723.md` | ✅ |
| `docs/coordination/项目执行计划.md §10.16` | ✅ |

### 7.2 盲集纪律复核（自动检查项）

| 检查项 | 通过条件 |
|---|---|
| 是否访问 `blind_val_v1` / `blind_val_v2` / `lockbox` | **未访问** |
| 是否访问 OpenFire | **未访问** |
| 是否访问 Indoor Fire Smoke | **未访问** |
| 是否覆盖本地 7 个历史 best.pt（`F:/AI/fire_project/runs/yolo11n_*`） | **未覆盖** |
| 是否修改 `EXPECTED_SHA` / `candidates_val.yaml` | **未修改** |
| 是否修改 `docs/repro_yolo_4_candidates.md` 主体内容 | **未修改** |
| 是否把云端密码写入脚本 / 日志 | **未写入**（本任务不上云） |

### 7.3 三方对比表（核心结论字段）

| 训练环境 | seed=20260630 F1 | seed=20260631 F1 |
|---|---|---|
| 本地主力（已训） | n/a | n/a |
| G3 云端 RTX 4090 | 0.9018 [0.8677, 0.9337] | 0.9096 [0.8769, 0.9388] |
| **本任务 本地 RTX 4060** | **TBD** | **TBD** |

报告需明确：F1 漂移主要归因 = 训练栈 / 推理栈 / 数据

## 8. 明确不做

1. 不动 7 个本地历史 best.pt
2. 不动 `scripts/yolo_repro_db.py::EXPECTED_SHA`
3. 不动 `configs/candidates_val.yaml`
4. 不动 4 个 data.yaml
5. 不重训 7 个 sub-model（本次只跑 2 个）
6. 不混合 Indoor / OpenFire / D-Fire / 官方数据训练
7. 不调 conf_threshold / 融合权重 / TTA / 切片参数
8. 不调 epoch / lr / batch / seed
9. 不上云

## 9. 一句话

**Follow-up #2 = 本地 RTX 4060 双路并发重训 seed=20260630 + seed=20260631，与 G3 云端 F1 漂移对比，做归因分层（训练栈 vs 推理栈 vs 数据），不动本地任何产物。**
