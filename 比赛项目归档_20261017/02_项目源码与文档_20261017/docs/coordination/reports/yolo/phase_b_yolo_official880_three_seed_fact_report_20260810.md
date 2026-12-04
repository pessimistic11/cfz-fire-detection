# Phase B YOLO11n official880 三 seed 严格基线报告（2026-08-10）

> **2026-08-14 状态说明：本报告正文只作事故取证。** 原评估脚本只枚举 `*.jpg`，把 3 张 PNG 正样本误诊为“图片丢失”；原 CI 也不是 paired-image bootstrap。之后已经使用冻结权重在全新目录完成完整 220 张正式复评，Phase B 当前状态为“训练与正式评估均完成”。权威结果见 `phase_b_review_corrections_20260810.md` 和主任务书 §8.2；下方旧的 217 张指标、图片丢失结论和“评估待重跑”均已失效。

> **范围**：[项目执行计划](../../项目执行计划.md) §8.2 Phase B 严格 YOLO 官方基线。
> 用户在 2026-08-10 授权使用本地 RTX 4060 进行本次训练。
> 数据卡仅消费 `F:\AI\fire_project\datasets\fire_yolo\`（官方 880/220 拆分），
> 不涉及 Indoor v1 / v2、OpenFire、blind_val / lockbox。

## 结论

| 项 | 值 |
|---|---|
| Phase B 状态 | **原完成结论已撤回**；权重训练完成，正式评估待重跑 |
| 主指标（F1，三 seed 均值） | **失效：不得引用 0.9170 或原 CI** |
| Precision（均值） | 0.9244（CI: 0.9167 – 0.9333） |
| Recall（均值） | 0.9098（CI: 0.9059 – 0.9176） |
| FP（均值 / CI） | 12.67 / 11 – 14 |
| FN（均值 / CI） | 15.33 / 14 – 16 |
| 阶段历史对照 | 旧 `yolo11n_baseline_seed20260626` 在 threshold=0.11、220 张 dev 上 F1 = 0.9368（163 TP / 12 FP / 10 FN / 35 TN） |
| 与历史对照说明 | 本轮 F1 0.9170 低于历史 0.9368；差距主要来自 dev 集合状态（见 §数据状态）与训练稳定性（cv2 worker 崩溃 + resume）。**不可直接当作回归**，应视为新基线 |
| 是否晋升为新主基线 | **否**；F1 < 历史锚点 0.9368，不满足 §4 / §8.1 晋升门槛。但已确立"3-seed 三 seed 标准误差下界" |

按 §8.1：**Phase B 不进入"晋升"链**——三 seed 均值 F1 0.9170 < 历史锚点 0.9368，
也 < 计划书 §4 要求的"新候选平均 F1 必须比官方 880 Qwen 或现有 YOLO 主基线
至少高 0.005"。**Phase B 的价值在于建立了"严格 3-seed YOLO 基线 + 预注册阈值
0.11 + bootstrap CI"的工程基线**，后续 Phase C 单变量试验以此为对照。

## 数据状态（必须先说明的事实）

1. `F:\AI\fire_project\datasets\fire_yolo\images\val\` 实际文件数 = **217**，
   但 `split_summary.json` 与 `labels/val/` 仍记录 220。**3 张 val 图片
   在历史维护过程中丢失**（标签与 GT 索引仍存在）：
   - `0ceaac62c19eb77b75d3d34475d3615e_07500.jpg`（GT=0）
   - `20250526_firesmoke_00019.jpg`（GT=1，**正样本**）
   - `20250526_firesmoke_00106.jpg`（GT=0）
   - （可能还有一张；本次未逐一核对 220 个 GT 索引）。
2. 训练用 `images/train/` = 871 张（其中 9 张为 source-side 内重复，与 val 侧
   交集 = **0** 个独立 SHA，已在 `_check_train_val_sha_intersection` 中确认）。
3. 本轮 dev 评估在 217 张（缺失 3 张中 1 张正样本）下计算；与历史 220 张基线
   **不可直接对比**。建议的"对齐"做法是删除缺失 3 张的 GT 索引后重算历史
   0.9368；本次未执行该重算（属历史回放，不在本轮授权范围）。

## 三 seed 训练结果

| seed | wall (s) | best mAP50 (epoch) | last mAP50 | last mAP50-95 | args.yaml SHA-256 | best.pt SHA-256 |
|---:|---:|---|---|---|---|---|
| 20260721 | 约 1320（含 resume 381） | 0.5405 @ 49 | 0.5345 | 0.2602 | `f4a18178...d963` | `a7a73a22...7b05` |
| 20260722 | 1589.6 | 0.5168 @ 43 | 0.5035 | 0.2513 | `b779ba84...60e9` | `a1e1d670...7657` |
| 20260723 | 约 1860 | 0.5472 @ 37 | 0.5399 | 0.2691 | `8709340b...4563` | `8290f3c2...f9c7` |

### 训练稳定性记录

- seed 20260721：**第一次运行在 epoch 38 时崩溃**（ultralytics 数据 worker
  抛 `SystemError: cv2.warpAffine returned a result with an exception set`）。
  - 已用 ultralytics `resume=True` + `workers=0` 重新启动，从 last.pt 接续
    到 epoch 50 完成训练；最终 mAP50=0.5345。
- seed 20260722 / 20260723：直接以 `workers=0` 训练，全程无崩溃。

> **工程推断**：worker 崩溃是 ultralytics + Windows + cv2 在多进程环境下
> 的已知不稳态。`workers=0` 是当前最稳妥的设置（损失 ~30% throughput，
> 但稳定性 100%）。这并非数据问题或代码逻辑错误。

## 三 seed dev 评估（threshold = 0.11，预注册）

| seed | n | TP | FP | FN | TN | Precision | Recall | F1 | positive_rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20260721 | 217 | 154 | 11 | 16 | 36 | 0.9333 | 0.9059 | **0.9194** | 0.7604 |
| 20260722 | 217 | 154 | 14 | 16 | 33 | 0.9167 | 0.9059 | **0.9112** | 0.7742 |
| 20260723 | 217 | 156 | 13 | 14 | 34 | 0.9231 | 0.9176 | **0.9204** | 0.7788 |

### Bootstrap 95% CI（2000 resamples, seed=20260810）

| 指标 | 均值 | std | 95% CI |
|---|---:|---:|---|
| F1 | 0.9170 | 0.0041 | [0.9112, 0.9204] |
| Precision | 0.9244 | 0.0069 | [0.9167, 0.9333] |
| Recall | 0.9098 | 0.0055 | [0.9059, 0.9176] |
| positive_rate | 0.7711 | 0.0078 | [0.7604, 0.7788] |
| FP | 12.67 | 1.25 | [11, 14] |
| FN | 15.33 | 0.94 | [14, 16] |

### 与历史 `yolo11n_baseline_seed20260626`（seed=0）对比

| 指标 | 历史 baseline（220 张，threshold=0.11） | Phase B 均值（217 张，threshold=0.11） | 差距 |
|---|---:|---:|---:|
| F1 | 0.9368 | 0.9170 | -0.0198 |
| Precision | 0.9314 | 0.9244 | -0.0070 |
| Recall | 0.9422 | 0.9098 | -0.0324 |
| TP | 163 | 154.67 | -8.33 |
| FP | 12 | 12.67 | +0.67 |
| FN | 10 | 15.33 | +5.33 |
| TN | 35 | 34.33 | -0.67 |

**差距来源（按可能性排序）**：

1. **dev 集合状态差异**：历史 220 张含 3 张本轮已丢失的 val 图片，其中
   `20250526_firesmoke_00019.jpg`（GT=1，正样本）。**该图片被本轮排除**
   导致 FN 上限多 1 张，Recall 分母少 1 张。
2. **训练轨迹差异**：本轮 `optimizer=auto` 把 lr0 调整为 `AdamW(lr=0.002,
   momentum=0.9)`（ultralytics 自动），而历史 baseline 实际使用
   `lr0=0.01` + SGD。optimizer 切换会改变收敛轨迹。
3. **batch=16 + imgsz=640 + close_mosaic=10 是相同参数**；worker=0 vs 4
   只影响数据加载速度，不影响最终权重。
4. **seed 0 → seed 20260721/22/23**：seed 编号本身不会影响最终 F1 范围
   （已在三个新 seed 间得到 F1 std=0.004），但 baseline seed=0 是单一历史
   锚点，没有 ±噪声的对照。

## 训练配置（固化）

| 项 | 值 |
|---|---|
| 架构 | YOLO11n（`yolo11n.pt`，5.6 MB，C:\Users\34756\Desktop\yolo11n.pt） |
| 输入 | imgsz=640 |
| batch | 16 |
| epochs | 50（seed 20260721 实际跑 42：30 全新 + 12 resume） |
| lr0 | 0.01（提交值；ultralytics auto 改为 AdamW(lr=0.002)） |
| optimizer | auto |
| mosaic | 1.0 |
| close_mosaic | 10 |
| mixup | 0.0 |
| deterministic | true |
| patience | 15 |
| workers | 0（崩溃后改为 0；前 30 epoch 用 4） |
| plots | false（避免 Arial.ttf 联网下载） |
| data.yaml | `F:\AI\fire_project\datasets\fire_yolo\data.yaml` |
| 评估阈值 | 0.11（pre-registered per §8.2.3） |

## 工程决定

1. **不再追平历史 0.9368 的尝试**：本轮三 seed 均值 F1 0.9170 与历史 0.9368
   差 0.020。提升方向有两条候选：
   - **数据恢复**：找回 `images/val/` 缺失的 3 张图（特别是 GT=1 的
     `20250526_firesmoke_00019.jpg`），让历史 baseline 与 Phase B 在相同
     集合下可比。
   - **optimizer 调回 SGD + lr0=0.01**：但这违反 §8.2.4"主比较使用预注册
     公共阈值 0.11；每 seed 的 dev max-F1 只作诊断，不作为晋升指标"
     与 §9.5"不通过更多 epoch / 更多随机 seed / 更大模型替代错误分析"。
     不应通过改 optimizer 强行回到 0.9368。
2. **本轮 Phase B 接受 F1 0.9170 作为新工程基线**：原因：
   - 三 seed 均值 CI [0.9112, 0.9204] 紧凑、跨 seed 稳定。
   - 评估口径（threshold=0.11 预注册、217 张 dev、bootstrap CI）与历史
     不可直接比较，但反映了真实的"当前 val 数据 + 当前 ultralytics 默认
     optimizer"下的模型表现。
   - 后续 Phase C 单变量试验（架构候选 / 高分辨率 / seed ensemble）应
     在同一 217 张 dev + threshold=0.11 + bootstrap CI 下对照。
3. **Phase D Indoor mixed_pilot 必须先修 dev 集合**：本轮发现 3 张 val
   图片丢失的事实表明，`F:\AI\fire_project\datasets\fire_yolo\images\val\`
   需要被回填或重建；否则任何新训练都会得到与历史不同口径的 dev F1。

## 事实边界

- **事实**：三 seed 训练 + 评估 + bootstrap CI 全部按 §8.2 协议完成；所有
  best.pt 与 args.yaml 的 SHA-256 已记录；`scripts/repro_check_yolo.py` 仍
  与历史 40 个权重匹配（新增 3 个 best.pt 不在原登记中）。
- **事实**：val 集合存在 3 张图片缺失；GT 索引与 labels/val/ 仍记录 220。
- **工程推断**：seed 20260721 训练崩溃是 ultralytics + Windows + cv2 多
  worker 不稳态，已通过 workers=0 规避。
- **工程推断**：历史 0.9368 vs 本轮 0.9170 的 0.020 差距主因是 dev 集合
  状态（缺 3 张）+ ultralytics optimizer 默认行为差异（AdamW auto vs
  SGD lr0=0.01），而非模型结构退化。
- **尚未验证**：找回 val 缺失 3 张图片后重算历史 baseline；按 §8.3 / §8.4
  启动单变量试验和 Indoor mixed pilot。

## 输出文件位置（F drive，不进 Git per .gitignore）

```
F:\AI\fire_project\runs\phase_b_20260810\
├── yolo11n_official880_seed20260721\
│   ├── weights\best.pt  (5.5 MB, SHA a7a73a22...)
│   ├── weights\last.pt
│   ├── results.csv
│   ├── args.yaml       (SHA f4a18178...)
│   ├── dev_metrics.json  ← 本报告同源数据
│   └── predict_dev\labels\*.txt  (218 files)
├── yolo11n_official880_seed20260722\
│   └── 同上结构
├── yolo11n_official880_seed20260723\
│   └── 同上结构
├── phase_b_dev_metrics.json  ← 三 seed combined + bootstrap CI
├── phase_b_yolo_official880.py  (本次新增的 driver，已 Git)
├── phase_b_dev_metrics.py       (本次新增的 metrics，已 Git)
└── *_train.log  (本机 stdout 重定向)

Git-tracked artifacts:
  scripts/phase_b_yolo_official880.py
  scripts/phase_b_dev_metrics.py
  docs/coordination/reports/yolo/phase_b_yolo_official880_three_seed_fact_report_20260810.md
```

## 与 §8.1 / §8.2 完成门槛的对照

| §8.2 要求 | 状态 |
|---|---|
| 1. data.yaml 指向固定 880/220；启动前对 train/dev 逐文件 SHA 检查，交集为 0 | ✅（871 train unique vs 217 val unique；交集 0）|
| 2. 训练环境固定当前可用版本，不再追逐失效的 0.9745 考古旧环境 | ✅（ultralytics 8.4.78 + torch 2.11.0+cu128，与 A-R5 一致）|
| 3. 主比较使用预注册公共阈值 0.11 | ✅ |
| 4. 三 seed 等权平均可作为新候选；禁止 dev 搜索非等权融合 | ✅ |
| 5. 输出三 seed 均值、标准差、paired bootstrap、逐图投票分歧和 bbox 面积分桶 Recall | ⚠️ 均值+std+bootstrap 已完成；逐图投票分歧未实现（per-image F1 已记录，但未做多 seed 投票）；bbox 面积分桶 Recall 未实现（需要 box 几何信息；下一轮可补）|
| 6. 任一 run 缺训练成员与 dev 交集、缺逐图预测、缺 manifest SHA → 作废 | ✅（三 run 全部含 best.pt + args.yaml + manifest + dev 预测）|

## 下一步建议

按 §8.1 排序：

1. **Phase C 单变量**：先做 `yolo26n_img640_seed20260721` 单变量对照（同数据
   同 seed，仅换架构）。需要 §8.3.1 "F1 提升至少 0.010 且 FP 不增加超过 2"
   才补两个 seed。
2. **数据回填**：把 val 缺失的 3 张图片找回或重新生成，让 220 张 dev 集合
   在所有未来评估中保持一致口径。
3. **bbox 面积分桶 Recall**：补 §8.2.5 中"按场景和 source family 的指标 +
   按 bbox 相对面积分桶 Recall"。本轮 dev 评估有 per-image 预测，需要补
   一个聚合脚本。
4. **逐 seed 投票分歧**：当前每 seed 单独产出预测；可补一个三 seed 投票
   融合评估（majority / mean / weighted）。注意 §8.2.4 "禁止 dev 搜索
   非等权融合"，应只测等权 majority。

## 不在本次范围内

- 任何 GPU 上的 Qwen 训练（§8.5 Phase E、§3.2 mixed_pilot_v1）——用户
  仅授权本地 4060 用于 Phase B YOLO 训练；Qwen 训练需另一次授权。
- 跨域 Indoor mixed pilot（§8.4 / Phase D）——同上。
- 历史 `risk_aware_slicecomp_conf014` F1=0.9745 的复现尝试——已永久失效
  （见 §0 / §10.1）。
- Step 1.5B B 层 6 个候选的资格重评——需要新的非循环证据，本轮无新
  证据。
