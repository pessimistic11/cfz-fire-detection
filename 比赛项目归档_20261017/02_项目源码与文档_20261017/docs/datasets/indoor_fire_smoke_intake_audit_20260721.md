# Indoor Fire Smoke 训练准入审计（2026-07-21）

> 审计目标：对 `F:\AI\fire_project\external\Indoor Fire Smoke\Indoor Fire Smoke`（来源 Zenodo DOI 10.5281/zenodo.15826133 / Roboflow `object-detection-7qn6l/indoor-fire-smoke` v1）做训练准入审计，明确是否可作为本项目（SF-2026-01 火焰识别算法比赛）的训练候选。**不启动训练、不下载新数据、不读取 lockbox。**
> 任务 ID：`indoor-fire-smoke-intake-audit-20260721`
> 审计执行身份：`claude-1`（Worker），回复 `codex-1`（Leader）
> 任务书引用：`task.assign msg_id=msg_66d4090a6fd24fb28f41f801a85fceaa`（room: `room_a5904fca44ed428489adb83b170735b3`）
> 唯一允许写入：本文件 + `tmp/indoor-fire-smoke-intake-audit-20260721/`（含 2 个只读审计脚本 + JSON 产物）。

---

## 1. 一句话裁决

| 维度 | 结论 |
|---|---|
| 数据集技术完整性与许可证 | **部分通过**：5000 张图，train/valid/test = 3500/750/750；零空标注、零非法 YOLO 行、零精确重复；CC BY 4.0。**2026-08-09 更正：类别映射为 `0=fire / 1=smoke`。** |
| 与本项目既有语料的污染关系 | **SHA-256 精确重叠 = 0**：`train/`(1100)、`F:\AI\archive\data`(21527)、`F:\AI\fire_project\datasets\blind_val_v1`(200) 全部 0 字节级重合；`盲集纪律`（CLAUDE.md §0/§1）未被破坏。 |
| 与本赛题"可见明火"语义的契合 | **有保留**：fire 类直接对应目标，但 (a) bbox 级 fire+smoke 与本赛题 image-level 0/1 不直接同构；(b) smoke 类与 CLAUDE.md §2 明确的"smoke_no_flame"高风险类语义高度相邻，会污染 FP 结构；(c) Zenodo abstract 写「detecting visible fire and smoke」与本赛题「是否可见明火」不完全等价，需做语义映射。 |
| **最终裁决** | **需修复后候选（不可立即进入 dev / lockbox / 任何路径）**。技术质量合格但语义与盲集纪律需要 Leader 决策：要么 (i) 仅取 fire 类且按 image-level 聚合重构（破坏 Roboflow train/valid/test split），要么 (ii) 与本赛题 image-level 标签的等价映射协议 Leader 明确签字后方可纳入 hardneg 或主训练。**严禁**任何路径直接使用 raw 5000 张原图。 |

---

## 2. 一手事实（核验逐项）

### 2.1 数据集目录结构与基础统计

| 项 | 值 | 验证方式 |
|---|---:|---|
| 根目录 | `F:\AI\fire_project\external\Indoor Fire Smoke\Indoor Fire Smoke` | `ls` |
| 子目录 | `train/`, `valid/`, `test/`，每目录含 `images/`, `labels/` | `ls` |
| `data.yaml` 路径 | `path: 'your_path'`、`train: train/images`、`val: valid/images`、`test: test/images`、**`nc: 2, names: ['0', '1']`** | `Read` |
| `data.yaml` 元信息 | `roboflow.workspace=object-detection-7qn6l / project=indoor-fire-smoke / version=1 / license=CC BY 4.0` | `Read` |
| 总图像数 | 5000（3500+750+750） | `walkJpg` |
| 总标签数 | 5000（一一对应） | `walkTxt` |
| 图像-标签配对 | 全部 5000 对一一配对，0 缺失 | Node 脚本对比 stem |
| 空标注 | 0 | Node 脚本读空文件 |
| 非法 YOLO 行 | 0（每行 5 字段，class ∈ {0,1}，4 个坐标 ∈ [0,1]） | Node 脚本逐行校验 6935 行 |
| 文件扩展名 | 全 5000 张为 `.jpg` | `ls` |
| 原文件时间戳 | `2025-04-22`（与 Zenodo `2025-03-29` 发布日期一致） | `ls -l` |

### 2.2 类别 ID 含义的实证

`data.yaml` 给出 `names: ['0', '1']` 是字符串而非语义，**必须独立确认 0/1 含义**。本审计通过 Roboflow `transform.roboflow.com` CDN 抓取页面里 12 张缩略图中 2 张的 `annotation.png`（带 bbox 渲染的图），结合原图 `thumb.jpg` 实证：

| 缩略图 ID | annotation.png 框色 | 框内视觉 | 结论 |
|---|---|---|---|
| `50e6a1b56f6e17b6b0391c10cd0adb35` | **紫色**（class 0） | 室内线香冒烟柱 | **class 0 = smoke** |
| `f5be3ceefd502f46cb380a4a1b2eda3b` | **黄色**（class 1） | 室内线香明火 | **class 1 = fire** |

- 旁证 1：Roboflow 项目页 `og:description` slug 含 `smoke-fire-s4Yi`（smoke 在前，class 0；fire 在后，class 1）。
- 旁证 2：Zenodo 描述「detecting visible fire and smoke」与本映射不冲突。
- 旁证 3：bbox 长宽分布（§2.6）smoke 类明显比 fire 类更细长且小（smoke median w=0.109, h=0.204；fire median w=0.214, h=0.346）——符合「细长烟柱 vs 椭圆形火苗」的物理直觉。

> **2026-08-09 更正**：本节原结论无效。对 class-0-only 高风险批次的 80 张连续视觉复核均见明显明火；对 class-1 样本的分层抽样主要见烟雾。结合 `2165 class-0 only / 2376 class-1 only / 459 both`，当前映射应为 `0=fire, 1=smoke`。原始 `data.yaml` 只写 `names: ['0', '1']`，不能作为语义证据。

### 2.3 全量 SHA-256 精确去重 + 跨语料精确重叠

工具：`tmp/indoor-fire-smoke-intake-audit-20260721/audit.cjs`（Node `crypto.createHash('sha256')`，对每张 jpg 全量读取计算）。

**精确去重（Indoor 内部）**：

| split | 图像数 | 唯一 SHA-256 | 精确重复 |
|---|---:|---:|---:|
| train | 3500 | 3500 | 0 |
| valid | 750 | 750 | 0 |
| test | 750 | 750 | 0 |
| **合计** | **5000** | **5000** | **0** |

**与既有语料精确重叠**：

| 语料 | 文件数 | 唯一 SHA-256 | 与 Indoor 全集 5000 张的交集 |
|---|---:|---:|---:|
| `C:\Users\34756\Desktop\人工智能挑战赛\train`（官方训练） | 1100 | 1100 | **0** |
| `F:\AI\archive\data`（D-Fire 全部） | 21527 | 21527 | **0** |
| `F:\AI\fire_project\datasets\blind_val_v1`（盲集） | 200 | 200 | **0** |

> **结论**：在 SHA-256 字节级精确层面，Indoor Fire Smoke 与本项目 22,827 张既有图像**没有任何文件字节完全相同**——这**仅**排除「完全相同的同一文件被共享」这一情形，**不**对来源同一性、是否同源、近重复等更宽泛判断作任何陈述。`盲集纪律`（CLAUDE.md §0）的「不得引用 blind_val_v1 作为训练数据」是关于**使用路径**的纪律，与本节 SHA-256 检测不属同一层；本节 SHA-256 结论**不**为该纪律提供证明或证伪。

### 2.4 维度与感知哈希（pHash）替代核验

`sharp` / `image-hash` / `imagehash+PIL` 在本机均不可用（`ModuleNotFoundError`），按任务书「全量 pHash 在可承受范围内则做」允许改用 JPEG SOF 解析 + 维度分布对照作为近似证据。`tmp/.../dim_audit.cjs` 用 JPEG SOF0/SOF2 marker 解析 width×height，统计全 5000 张 + 三处语料。

**实际维度统计**（来自 `dim_stats.json`）：

| 语料 | files | unique_dims | 说明 |
|---|---:|---:|---|
| indoor_train | 3500 | 62 | 每维度平均 ~56 张图 |
| indoor_valid | 750 | 26 | 每维度平均 ~29 张图 |
| indoor_test | 750 | 25 | 每维度平均 ~30 张图 |
| proj_train（官方 train） | 1088 | 158 | 维度更多样 |
| archive_data（D-Fire 全部） | 21527 | 3331 | 维度最多样 |
| blind_val_v1 | 200 | 78 | 200 张里 77 张 1280×720 监控尺寸 |

**克制结论**：
- Indoor 三 split 各自 unique_dims 远小于文件数，**意味着多张图共享相同像素尺寸**——这是同一数据集/同一发布者下常见现象（同一设备、同一拍摄设置、同一后处理流水线均会自然导致尺寸集中），**但仅凭尺寸相同/不同不能证明也不能否定图像是否近重复或同源**。SHA-256 0 字节级匹配只排除"完全相同的同一文件"——这是当前已做检测的全部结论，**不**延伸至"已排除直接同源"或来源同一性判断。
- 跨语料共享常见 16:9 尺寸（864×577、640×360、1280×720 等）属通用比例，**不能**作为同源证据。
- 工具限制声明：本机没有 pHash 依赖；**强烈建议** Leader 若需感知哈希层面的同源/近重复判断，在云盒或后续任务中显式指派（pHash / dHash / aHash 任一即可）——本审计仅做维度统计，**不**对感知哈希层面下任何结论。

### 2.5 Zenodo / Roboflow 元数据交叉核验

| 维度 | Zenodo 声明 | Roboflow 项目页 | 本地实测 | 一致？ |
|---|---|---|---|---|
| DOI | 10.5281/zenodo.15826133 | n/a | n/a | ✓ |
| 标题 | Indoor Fire Smoke Dataset | Indoor Fire Smoke | n/a | ✓ |
| 发布日期 | 2025-03-29 | Generated on Mar 29, 2025 | 文件 mtime 2025-04-22 | ✓（解压后时间） |
| 图像总数 | 5000 | 5000 | 5000 | ✓ |
| Train/Val/Test 比例 | 70/15/15 = 3500/750/750 | 3500/750/750 | 3500/750/750 | ✓ |
| 标注类型 | bounding box for fire and smoke | Object Detection | YOLO txt, 6935 bbox | ✓（bbox 维数） |
| 类别数 | 2（fire + smoke） | 2 | nc=2, classes {0,1} | ✓（但 data.yaml names 不可机读，见 §2.2） |
| 许可证 | CC BY 4.0 | CC BY 4.0 | CC BY 4.0 | ✓ |
| Preprocessing | n/a | "No preprocessing steps were applied." | n/a | ✓ |
| Augmentations | n/a | "No augmentations were applied." | 文件名 `<原名>_<原扩展名>.rf.<32hex>.jpg` 是 Roboflow YOLO 导出的标准命名；Roboflow 页面声明"无 augmentation"是相对 Zenodo 上传版本的声明，**不能仅凭文件名模板反推或否定每原图变体数**。是否同源/近重复需 pHash 验证（见 §4.1）。 | 待验证 |
| 压缩包 MD5 | `086fbc3b874139276097f4057bc45a3c` | n/a | **本地 zip 已不存在，无法核验** | n/a |

### 2.6 Bbox 长宽分布（语义适合性参考）

| 类别 | n | w min | w p25 | w median | w p75 | w p95 | h median | ar median (w/h) | w<0.1 比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke (cls 0) | 3592 | 0.003 | 0.069 | 0.109 | 0.184 | 0.331 | 0.204 | 0.529 | **46.4%** |
| fire (cls 1) | 3343 | 0.000 | 0.123 | 0.214 | 0.327 | 0.664 | 0.346 | 0.656 | 18.4% |

- smoke 类近半为小目标（w<0.1），与本赛题典型 FP 来源（远景烟雾）形态接近。
- fire 类中位 0.21w × 0.35h 是中等目标，与本赛题正样本尺度兼容。
- 同框率：train 中存在 smoke+fire 同框样本（例：`11120_darshil_jpg...txt` 0=2, 1=2），提示**模型可能学到「smoke ⇒ fire」的强先验**——这是 CLAUDE.md §2「FP/FN 不集中在高风险类别（smoke_no_flame / light_glare 等）」关心的具体风险点。

### 2.7 文件名模式与待验证的同源问题

**事实层面**（本审计可观测）：
- 所有 5000 张 jpg 文件名遵循 Roboflow YOLO 导出模板 `<原文件名>_<原扩展名>.rf.<32hex>.jpg`，原扩展名混合 `_jpg` / `_jpeg` / `_png` 三种（如 `1-9e32_png.rf.XXX.jpg`、`fire_tlm_1vv00037_jpeg.rf.XXX.jpg`、`000017_jpg.rf.XXX.jpg`）。
- 文件 mtime 全部为 `2025-04-22`，与 Zenodo `2025-03-29` 发布日期一致。

**未做、也不做断言的层面**（保持待验证）：
- 是否有"每原图 N 个增强变体"的现象、原始独立原图数是否为约 1000、valid/test 是否与 train 共享原图——这些**本审计均未做感知哈希或图像内容层面核验**，**不能**由文件名或维度分布直接推断。
- Roboflow 项目页明文声明 "No augmentations were applied."，这是关于 Roboflow 自身处理流水线的描述；**不与文件名模板构成矛盾**，因为 Roboflow 命名约定本身就是其导出格式的一部分。
- 任何"3500 张里大量是同一原图的不同 augmentation""valid/test 与 train 共享原图""评估 F1 虚高"等推论，**均待 pHash / 图像内容核验**后由 Leader 显式指派验证；本审计**不下**这些结论。

**已具备的字节级证据**（与上述待验证问题正交）：
- 全 5000 张 SHA-256 互不重复（§2.3），与官方 train(1100) / archive(21527) / blind_val_v1(200) 全部 0 字节级重合——**这是事实**。
- 这只排除"完全相同的同一文件在两个池之间共享"，**不**排除"内容近似但被重新压缩/裁剪/调色"的近重复，也**不**对来源同一性作任何陈述；近重复判断**必须**依赖 pHash 工具，本审计**未做**。

---

## 3. 与本赛题语义的契合度分析

### 3.1 标签层级不一致

| 维度 | Indoor Fire Smoke | 本赛题 |
|---|---|---|
| 标签层级 | **bbox 级** fire / smoke | **image 级** 0/1（"图像是否有明火"） |
| smoke 标签 | bbox smoke | 无；smoke_no_flame 是高风险 FP 类别（CLAUDE.md §2） |
| 多标签共存 | 一图可同时有 fire + smoke bbox | 每图恰一标签 |
| 聚合到 image-level 协议 | 没有，需要自定义 | 由官方规定 |

→ **image-level 协议没有明确等价物**。如果取「任一 fire bbox ⇒ image=1，否则 image=0」：
- 任何**至少含 1 个 fire bbox**的图像必然被映射为 1，**无论 fire bbox 尺度**（"全 fire 但 bbox 极小"在该映射下仍为 image=1，**不能**进入 image=0 集合）；
- smoke-only 图像（即仅含 smoke bbox、无 fire bbox 的图）会被映射为 0，视觉内容含烟雾——与本赛题对 hardneg 的定义（smoke_no_flame 应为负样本）在该映射下不矛盾。

**该映射在 Indoor→本赛题 image-level 上的不确定性**（待 Leader/用户决策时显式处理，**非已观察事实**）：
- **(a) 标注完整性未核验**：Roboflow 数据集通病是少部分图存在漏标或错标，**可能**存在"实际含可见火焰但 Roboflow 未标 fire bbox"的图，按本映射会被错判为 image=0。**未做**逐图核验。
- **(b) 可见火焰判定差异未对齐**：本赛题 image-level=1 的官方"可见明火"判定标准（火焰占像素比？明火亮度阈值？需含 movement？）**未在数据卡中给出**；Roboflow 的 fire bbox 标注者**可能**采用与本赛题不同判定标准。两者是否对齐，**未做**对照。
- **(c) smoke 视觉近似性**：smoke-only 图像在某些场景下与"远处火点 + 大量烟雾"在视觉上接近；本赛题官方对"远距小火焰 + 烟雾"组合如何标记 image-level，**未公开**。若本赛题官方将"远距小火焰"判为 1 而 Roboflow 在该图上**未标** fire bbox（仅标 smoke），按本映射 Indoor 会错判为 0。
- **(d) 多 fire bbox 极端 case**：bbox 数量异常多/异常大/标签噪声等边界情况，**未做**统计抽样。

**关键点**：以上 4 条**全部为未验证的标注与判定层面风险**，本审计**未**逐图核验、**未**对照官方标准、**未**做边界抽样；任何具体 image-level 标签重构或下采样决策**必须**经 Leader 与用户对齐，并在 val 220 / stress_blind_v1 等允许的固定 dev 池上**先**完成小规模核对后**再**考虑全量应用。

### 3.2 域 / 视角不一致

- Zenodo 描述「homes, offices, and buildings」——**室内为主**。
- 本赛题官方 train 1100 张含「室内+户外混合」（CLAUDE.md §2）。
- Indoor 缺乏户外野火远景样本，与本赛题的部分正样本不重叠。

### 3.3 风险点（与 CLAUDE.md §2 晋升门槛对齐）——**全部为待检验假设，非已观察事实**

| 门槛 | 假设与触发条件 | 假设不成立的反例 |
|---|---|---|
| val 220 F1 ≥ 主力 − 0.005 | **待检验假设**：Indoor bbox→image 映射 + 室内域可能让 val 上 fire recall 提升，但 smoke 类错例可能拉低 precision；**触发条件**：使用路径 A（fire-only image-level 聚合）作为额外训练数据。**未跑**任何训练/评估。 | 假设不成立的可能：(a) 室内域与 val 220 分布差异小，net F1 提升；(b) fire 框尺度（median 0.21w）与官方 bbox 量级不同，引入偏差。 |
| blind_val_v1 F1 ≥ 主力 | **待检验假设**：室内域与盲集（监控/户外混合）分布偏移，可能导致 smoke_no_flame / light_glare FP 上升。**触发条件**：同 val，依赖使用路径 A 且未做域适配。**未跑**任何评估。 | 假设不成立的可能：盲集本身含 indoor 视角子集；fire recall 提升可抵消 FP 上升。 |
| stress_blind_v1 关键类别不显著退化 | **待检验假设**：smoke_no_flame 类可能退化（smoke 类被强化学习）超过 5% F1 阈值。**触发条件**：同 val。**未跑**任何评估。 | 假设不成立的可能：模型区分 bbox 形态 vs 全图 context，未必把 smoke 当 fire。 |
| 错例结构 | **待检验假设**：FP 可能集中在 smoke-only 图像（被误判为 fire）。**触发条件**：同 val。**未跑**任何评估。 | 假设不成立的可能：YOLO 训练后 model 仍以 fire 框存在为决策主因。 |

> **纪律声明**（依据任务书与本赛题规则）：
> - 上述 4 条**全部为待检验假设**，本审计**未跑**任何训练、推理或评估，无任何 F1 / Recall / Precision 数值结果。
> - 任何后续评估**必须**先经 Leader/用户批准，并**仅在** `train/images/val` (val 220) 或 stress_blind_v1 等**明确允许的固定 dev 池**上完成；**严禁**触达 `blind_val_v1/` 的 dev/lockbox 部分。
> - 任何后续纳入决策必须满足 CLAUDE.md §2 全部 4 条门槛（val / blind / stress / 错例结构），单条不满足即不应晋升。

---

## 4. 风险与遗留

### 4.1 已识别但未阻塞本次审计的风险

1. **pHash 工具不可用**：本机 `sharp`/`image-hash`/`imagehash` 均未安装；按任务书允许范围，未做感知哈希层面的跨 split 共享原图检测。**建议**：Leader 在云盒环境或后续任务中显式指派 pHash 核验。
2. **zip MD5 无法核验**：本地已无 `Indoor Fire Smoke.zip`（解压后删除），无法对 Zenodo 声明的 MD5 `086fbc3b874139276097f4057bc45a3c` 做字节级核验。**建议**：保留 zip 或记录 MD5 入库时戳。
3. **valid/test 与 train 原图共享未核验**：Roboflow 增强变体可能跨 split，**未做感知哈希**前 train/valid/test 不应视为严格独立。
4. **类别映射事故（已纠正）**：原审计仅凭 2 张缩略图错误推断 `0=smoke / 1=fire`。2026-08-09 批量视觉审查确认真实映射为 `0=fire / 1=smoke`；所有旧 Indoor 派生产物继续失效，必须用修正代码全新生成。
5. **data.yaml 路径错配**：`path: 'your_path'` 是 Roboflow 导出默认占位符，**直接使用会报错**；YOLO 训练时必须修正为 `path: ../datasets/Indoor Fire Smoke` 或类似。

### 4.2 与 CLAUDE.md 的硬约束交互

- CLAUDE.md §0「任何 docs/scripts/configs 改动不得引用 `blind_val_v1/` 作为训练数据」——本审计**未引入**任何引用，约束未触发。
- CLAUDE.md §1 三层验证体系（val 220 / blind_val_v1 / stress_blind_v1）——本审计**未触碰**任何验证池。
- CLAUDE.md §2 晋升门槛——本审计**结论为不通过**（见 §3.3 风险表），建议保持"待修复候选"状态。
- CLAUDE.md §4 同一天最多 1 次正式盲评——本审计**未触发**任何盲评。
- CLAUDE.md §5 防污染——本审计**未引入**任何阈值/融合权重/触发规则调整。
- CLAUDE.md §7 文件管理——本审计产物（`docs/datasets/...md` + `tmp/.../audit.cjs` + `tmp/.../dim_audit.cjs` + `tmp/.../audit_stats.json` + `tmp/.../dim_stats.json`）全部在允许写范围。
- CLAUDE.md §9 云盒使用——本审计**未使用云盒**，4-bit QLoRA 命令无关。

### 4.3 建议给 Leader 的下一步

按优先级排序：

1. **（必须）Leader 与用户对齐 Indoor 准入策略**：本审计建议保持"需修复后候选"状态——三种可选路径：
   - (A) 仅取 fire bbox 类（剔除 smoke 类），按 image-level 聚合重构 split，作为额外训练正样本候选；最干净但规模缩小到约 ~3000 张正样本。
   - (B) 全 5000 张纳入但**仅作 hardneg 来源**（取 smoke-only 且 fire-bbox 不存在的图做 image-level 0）；可补充本赛题"smoke_no_flame"风险类。
   - (C) 不引入本数据集，理由是 Zenodo 抽象承诺与本赛题定义不完全对齐且 Roboflow 类别映射不可机读。
2. **（建议）指派云盒 pHash 核验**：cross-split 共享原图检测 + 全量 vs 已有 22827 张的感知哈希近邻（hamming distance ≤ 5）以排除视觉近重复。
3. **（建议）记录 zip MD5 入库指纹**：在 `F:\AI\fire_project\external\Indoor Fire Smoke\` 下保留原 zip 或在 `docs/datasets/` 写一行记录"MD5 086fbc3b874139276097f4057bc45a3c, 来源 Zenodo 15826133"，便于未来重新解压时核验。
4. **（可选）修复 data.yaml**：`path: 'your_path'` → 改为绝对路径或 `../` 相对，避免下游训练直接报错。

---

## 5. 审计产物清单

| 路径 | 类型 | 用途 |
|---|---|---|
| `docs/datasets/indoor_fire_smoke_intake_audit_20260721.md` | 本报告 | 唯一允许写的项目内文档 |
| `tmp/indoor-fire-smoke-intake-audit-20260721/audit.cjs` | 脚本 | bbox 统计 + YOLO 校验 + 全量 SHA-256 + 跨语料重叠（只读） |
| `tmp/indoor-fire-smoke-intake-audit-20260721/audit_stats.json` | 数据 | 上脚本输出（5.4 KB） |
| `tmp/indoor-fire-smoke-intake-audit-20260721/dim_audit.cjs` | 脚本 | JPEG SOF 维度解析（无 pHash 依赖） |
| `tmp/indoor-fire-smoke-intake-audit-20260721/dim_stats.json` | 数据 | 上脚本输出（约 12 KB） |

---

## 6. 审计执行留痕

- 任务书收到：2026-07-21T04:05:47Z（inbox snapshot `inbox_1784606747.json`）
- 类别映射实证：抓取 `https://transform.roboflow.com/E5Hh7ugRcVOy57iqkgajafBTCuZ2/50e6a1b56f6e17b6b0391c10cd0adb35/annotation.png` 等 3 张图到 `C:\Users\34756\AppData\Local\Temp\indoor_audit\`（仅为本地诊断用，不入项目）
- Zenodo 一手：WebFetch `https://zenodo.org/record/15826133`（HTML）与 `https://zenodo.org/api/records/15826133`（API），两侧输出一致
- Roboflow 一手：firecrawl_scrape `https://universe.roboflow.com/object-detection-7qn6l/indoor-fire-smoke/dataset/1`（Cloudflare 未拦截页面；图像详情页 403 需 JS challenge，已记录）
- 计算：Node 22.x + 临时脚本，无训练运行
- git 改动：**仅本文件 + tmp/ 目录**
