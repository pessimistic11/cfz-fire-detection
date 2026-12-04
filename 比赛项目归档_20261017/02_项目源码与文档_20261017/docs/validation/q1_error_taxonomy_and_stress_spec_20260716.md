# Q1 明火/烟雾边界错例分类与压力集设计

> 日期：2026-07-16
> 适用范围：所有进入 `stress_blind_v1` 的压力样本审核、所有 P0 / Q1 / Q2 在 `blind_val_v1 dev` 的错例复核，以及 `blind_val_v2 dev` 复核时的边界画像对比。
> 关联材料：
> - P0 同环境基线：`data/prototypes/qwen2vl_p0_slow_backend_baseline_20260715/`
> - Q1 epoch 2 产物（best 候选）：`data/prototypes/qwen2vl_pilot_q1_no_neftune_20260715/`（其中 `misclassified_images/` 已固化 4 张 FP/FN）
> - 既有命名规范：`docs/validation/STRESS_CANDIDATE_MINING_20260715.md`
> - 协议母版：`docs/validation/independent_validation_protocol.md`

## 0. 任务边界

- 本文档只做"分类树 + 复核规则 + 配额建议 + 必报指标"的静态规范，**不**调用训练、不修改任何候选权重、不进入 `blind_val_v1 dev/lockbox` 标签的二次创作、不触发外部数据下载、不修改 `scripts/`、`configs/`、`tests/`。
- 唯一允许的落地动作为：把"人工复核结果"作为新字段 `stress_subtype` 与 `flame_visibility` 写回到 `stress_blind_v1/labels_image.json` 与 `manifest.csv`，并触发 `append_blind_eval_record.py` 之外的常规台账更新；这些动作需另开任务执行，**本文不预先做**。

## 1. Q1 现状一句话

Q1 epoch 2 在 `blind_val_v1 dev` 上 F1 = 0.9714 (TP 68 / FP 2 / FN 2 / TN 66)。
- 同环境 P0 基线 F1 = 0.8730（FN 15 / FP 1）。
- Q1 用 ~17% 的额外 FN 换来了 Recall 0.7857 → 0.9714，且把 FP 维持为 2，方向是正的。
- 错例集中而非分散：4 张全部分布在烟雾-火焰边界——3 个 smoke_with_flame 漏报、1 个 only_smoke FP 仅 1 个 epoch（epoch 1 还有 11 个 FP，含 smoke_no_flame 误判），说明 Q1 学到了"烟雾+可见火焰"判据，但仍未稳定区分以下两种视觉模式：
  1. 烟雾把火焰遮成一团暗光 → 模型说"NO fire"。
  2. 烟雾/落日本身在画面中呈现类火焰色块 → 模型说"YES fire"。

## 2. Q1 epoch 2 错例画像（已固定）

| file_name | true_label | category | pred | 视觉复核（基于 `misclassified_images/`） |
|---|---|---|---|---|
| `blind_dfire_fire_and_smoke_0016.jpg` | 1 | `smoke_with_flame` | 0 (NO) | 夜间；画面 5% 区域出现一处高点光（疑似探照灯或火焰被远处物体遮挡），其余 95% 为纯黑；细看光源边缘看不到明显火焰纹理。 |
| `blind_dfire_fire_and_smoke_0055.jpg` | 1 | `smoke_with_flame` | 0 (NO) | 白天；大片灰-黑上升烟柱，烟柱内部在山脚出现一段橙色亮带，但被中前景的烟严重稀释，整幅图的"火焰色彩覆盖率" < 2%。 |
| `blind_dfire_only_smoke_0044.jpg` | 0 | `smoke_no_flame` | 1 (YES) | 白天；远景一片极稀薄的淡蓝灰羽流，地平线黏在地表，画面无任何亮色火焰色块；模型被烟的"覆盖范围 + 大气感"触发。 |
| `blind_dfire_only_smoke_0046.jpg` | 0 | `smoke_no_flame` | 1 (YES) | 黄昏；天色呈橙红，被染色的云+落日出现星形光晕 + 暖色烟云，整幅图高像素比例是 "类火焰色温"。 |

可观察到的两条共性：
1. FN：火焰存在但"火焰像素占比"极低或被烟雾遮挡 → 视觉语义正确，模型回答偏保守。
2. FP：图里没有火焰像素，但"色温/亮度"接近火焰，或出现一段长距离、薄云状的烟 → 模型回答偏激进。

## 3. 分类树（正/负例同时画）

所有 `stress_blind_v1` 样本必须能在下面找到唯一一类；无法归类的图像暂时归 `review_pending`，**不进** stress 池。

### 3.1 正例树（`label = 1`）

```
positive
├── visible_flame_now            # 当前帧肉眼看得到火焰色块
│   ├── clear_flame              # 火焰像素占比 > 5%，且未被烟雾遮挡
│   ├── small_far_fire           # 归一化火焰框面积 ≤ 0.02（P0 已采用此启发式）
│   └── backlit_or_occluded      # 火焰被烟/物体遮挡，但轮廓或光晕可见
│       ├── backlit_smoke        # 烟雾在火焰背面透出橙红
│       └── occluded_object      # 火焰被固体物遮挡，仅露光晕
└── smoke_drives_fire            # 当前帧只看到烟，没有可见火焰
    └── smoke_with_flame         # 上下文/元数据/前后帧确认火焰存在
```

### 3.2 负例树（`label = 0`）

```
negative
├── clear_background            # 无火无烟、无干扰色
├── no_fire_like_fire            # 易被误报为火
│   ├── sunset_or_dawn_glow     # 落日/霞光（包括云被染橙）
│   ├── bright_light_glare      # 灯具、探照灯、焊接弧、霓虹
│   ├── reflective_surface      # 玻璃、水面、油渍的反光高光
│   └── warm_color_object       # 暖色屋顶、暖色衣物、橙黄色广告
└── smoke_no_flame               # 有烟但火焰不可见（明火）
    ├── distant_thin_smoke       # 远、薄、与天色相近（如 0044）
    ├── backlit_smoke_cloud      # 烟本身被落日/朝霞照亮（0046 即此类）
    └── steam_or_vapor          # 蒸汽、加工烟、烹饪油烟
```

## 4. 视觉判定标准与人工复核规则

### 4.1 视觉判定标准（最小决策表）

对每一张待审核图像，**两位**复核者按以下顺序独立回答 4 个二值问题，再交叉：

1. 是否存在"像素级可见的火焰"——即 `(R+G)/2 > B + 50`，且在 8x8 邻域内连续 ≥ 4 像素？若 = 是 → 第 2 步可跳过，直接入 `positive`。
2. 是否存在"明确的烟雾"——半透明、灰白/灰黑、向上或随风向扩散，且与天色/背景可区分？若 = 否 → `clear_background`。
3. 是否存在"色温度 ≥ 2500K 的非火焰亮区"——夕阳/朝霞/灯具/高温表面/反光高光？若 = 是 → 进一步走 §4.2 区分是 `visible_flame_now` 还是 `no_fire_like_fire`。
4. 上下文（前后帧、图片 EXIF、视频源、源域名）是否证明该图位置附近有真实燃烧？若 = 是 → `positive/smoke_drives_fire/smoke_with_flame`；若 = 否 → `negative/smoke_no_flame/<sub>`。

### 4.2 关键类别判定细则

| 类别 | 进入条件 | 一票否决（一旦触发即归其他类） |
|---|---|---|
| `visible_flame_now/backlit_or_occluded` | 存在 (R+G)/2 > B + 50 的像素簇，但被烟/物遮挡仅剩轮廓或光晕 | 火焰像素簇连续面积 ≥ 64 像素 → 升为 `clear_flame`；火焰像素在归一化框内 ≤ 0.02 → 升为 `small_far_fire` |
| `positive/smoke_drives_fire/smoke_with_flame` | 无可见火焰像素，但元数据/前后帧/位置证据指向真实燃烧 | 4 票中任一票认为"无任何上下文证据" → 降为 `negative/smoke_no_flame/distant_thin_smoke` |
| `negative/no_fire_like_fire/sunset_or_dawn_glow` | 存在大面积暖色温（≥ 2500K）画面，无任何独立于光源的火焰像素 | 出现"独立于天空亮度的局部亮带" → 转 `backlit_or_occluded` |
| `negative/smoke_no_flame/backlit_smoke_cloud` | 烟云色温由落日/朝霞主导，烟本身不是燃烧产物 | 烟的"根部"贴近地表且有明显柱状上升 → 待复核 `smoke_with_flame` |
| `negative/smoke_no_flame/steam_or_vapor` | 蒸汽、加工烟、烹饪油烟等非燃烧烟雾 | 出现明火色块 → 必升为 `visible_flame_now` |

### 4.3 人工复核规则（不可绕过）

- 每张图必须由**两位**独立复核者过一遍 §4.1 的 4 题，全部一致才进 `stress_blind_v1`。
- 任何"颜色与上下文打架"（如第 3 题 = 是、第 4 题 = 是）必须三人复核，并以多数票决定。
- 所有复核者必须**先看 raw 原图再参考模型概率**，理由栏必须写一句"为什么不是 X"。
- 复核结果回写到 `labels_image.json` 的 `stress_subtype`、`flame_visibility`、`reviewer_note` 三个新字段，**不可只改 `category`**。
- 复核台账落到 `docs/validation/stress_review_log.md`（本文档不动该文件，留待后续任务建立）。

### 4.4 不可自动生成的类别（明确禁止）

以下类别**禁止**用弱标签（如 YOLO 分数、模型 logits、文件名匹配）自动生成，必须人工逐张复核（§4.3）：

1. `positive/visible_flame_now/backlit_or_occluded/*`——遮挡/背光场景中"是否真有火"需要上下文判据，弱标签几乎全是错的。
2. `negative/no_fire_like_fire/*`——夕阳/灯光/反光必须肉眼判断，YOLO 在这些图上的高置信恰恰是它最容易犯错的来源。
3. `negative/smoke_no_flame/backlit_smoke_cloud` vs `positive/smoke_with_flame`——后者必须上下文证据，前者会故意出现在日落/日出场景下，弱标签会把其中的一半错归为火。
4. `review_pending`——任何无法唯一归类的图，禁止用规则推断归档，宁可丢弃。

弱标签**可**用于"挖掘候选"，但只是筛子，决定能否进入审核；进入审核以后弱标签只是参考，**结论必须人工**。

## 5. 压力集配额建议（`stress_blind_v1`）

### 5.1 目标规模与样本结构

| 桶 | 目标张数 | 子桶（建议最低数） |
|---|---:|---|
| `visible_flame_now/clear_flame` | 12 | — |
| `visible_flame_now/small_far_fire` | 16 | 室内 4 / 室外 8 / 夜间 4 |
| `visible_flame_now/backlit_or_occluded` | 12 | `backlit_smoke` 8 / `occluded_object` 4 |
| `smoke_drives_fire/smoke_with_flame` | 20 | 其中 ≥ 8 张来自 Q1 当前 FN 的视觉等价位（背光/远距离/被烟遮） |
| `clear_background` | 10 | 必须包含 ≥ 4 张全天/无干扰 |
| `no_fire_like_fire/sunset_or_dawn_glow` | 14 | — |
| `no_fire_like_fire/bright_light_glare` | 8 | 含焊接/灯具/霓虹/探照灯 |
| `no_fire_like_fire/reflective_surface` | 6 | — |
| `no_fire_like_fire/warm_color_object` | 4 | — |
| `smoke_no_flame/distant_thin_smoke` | 8 | ≥ 4 张与 `0044` 视觉等价 |
| `smoke_no_flame/backlit_smoke_cloud` | 8 | ≥ 4 张与 `0046` 视觉等价 |
| `smoke_no_flame/steam_or_vapor` | 2 | — |
| 合计 | **120** | — |

其中 ≥ 8 张必须来自 Q1 epoch 2 的 FN/FP 视觉等价族（夜间背光火焰 1 + 远处烟柱中亮带 1 + 远距离淡薄烟 1 + 落日烟云 1，以及它们的视觉近邻但不同来源的 4 张）。

### 5.2 来源构成要求

| 子桶 | 来源 | 比例 |
|---|---|---|
| `dfire_*` 来源（val/test 子集，未被任何 YOLO/LoRA 训练使用） | 40 | % |
| 已签收的 `blind_val_v2` 外部正/负样本（Boreal、FLAME、Unsplash-glass、Pixabay-vapor） | 50 | % |
| 由人工重新采集（覆盖 §5.1 中 §4.4 禁止弱标签自动生成的 4 类） | 10 | % |

### 5.3 必备字段（写回 `labels_image.json`）

```jsonc
{
  "file_name": "...",
  "label": 1,                  // 仅二元标注
  "category": "smoke_with_flame",
  "stress_subtype": "smoke_drives_fire/smoke_with_flame",  // 主分类树路径
  "flame_visibility": "backlit_only|pixel_visible|absent",
  "review_status": "accepted",
  "reviewer": "manual_v2",
  "conflict_resolution": "majority_3_of_3",                 // 可选：曾出现冲突时的解决方式
  "source": "boreal_forest_fire_subset_b",
  "family": "boreal_backlit_smoke_2025",
  "used_for_training": false,
  "notes": "Q1 epoch2 FN 视觉等价；不可训练"
}
```

字段约束：
- `stress_subtype` 必须取 §3 分类树中的值，不允许自由文本。
- `flame_visibility` 只能是 `pixel_visible` / `backlit_only` / `absent`。
- `used_for_training` 必须为 `false`（沿用 `independent_validation_protocol.md` §6.1）。

## 6. P0 / Q1 必报指标（在 `blind_val_v1 dev` 与本压力集上都要算）

按 `evaluate_image_level.py` + `bootstrap_metric_ci.py` 现成接口直接出；本规范不引入新脚本。

| # | 指标 | 计算方法 | 报告门槛 |
|---|---|---|---|
| 1 | 整体 F1 / Precision / Recall + 95% bootstrap CI（按 `label` 分层，n_resamples=2000） | `bootstrap_metric_ci.py` | 任何池 < 30 张 → 不发整体指标 |
| 2 | 每个 `category` 的 TP/FP/FN/TN + category 级 F1 | `evaluate_image_level.py` 的 `per_category` | 每类 n ≥ 5 才报 |
| 3 | `flame_visibility=pixel_visible` 子集 F1 | 在 predictions.csv 上筛选后重算 | 每子集 n ≥ 5 才报 |
| 4 | `flame_visibility=backlit_only` 子集 Recall | 同上 | Q1 epoch 2 仍只有 2 张 FN，必须扩充样本后再谈此指标 |
| 5 | `flame_visibility=absent` 子集 Precision（也就是对抗 §3.2 中 4 类最关心的"我能不能不误报"） | 在 predictions.csv 上筛选后重算 | Q1 epoch 2 已含 2 张 FP（`smoke_no_flame`），此指标须 ≥ 0.95 才视为通过 |
| 6 | 每个 `stress_subtype` 的 FP_rate / FN_rate | 按 `category` 子集再按 `stress_subtype` 切 | §4.4 列出的 4 类必须 ≥ 8 张才报；任一类 FP_rate > 0.5 → 触发 §7 报警 |
| 7 | `small_far_fire` 的 Recall | 单列 | Q1 epoch 2 已 100%，P0 仅 16.7%，是主战场 |
| 8 | `smoke_with_flame` 的 Recall | 单列 | Q1 epoch 2 = 0.9524，缺的两张就是 §2 表里那两条 FN |
| 9 | `smoke_no_flame` 的 Precision | 单列 | Q1 epoch 2 = 0.0（FP=2/TP+FP=2），必须 ≥ 0.7 才视为通过 |
| 10 | 在 `stress_blind_v1` 上的预测正例率 | `positive_rate` | 越界 `<0.05` 或 `>0.95` 即视为推理塌缩，必须停评 |

`compare_candidates_blind.py` 输出的多候选对比表必须按本表 10 行全列，不允许只报 F1。

## 7. 报警规则（写进 `blind_eval_records.md`）

以下任一触发必须暂停下一轮盲评，并把对应类别移入 `stress_blind_v1` 的"高风险桶"作专项扩样：

1. §6 第 9 行（`smoke_no_flame` Precision） < 0.7，或 §6 第 10 行触发。
2. §6 第 6 行中任意 `stress_subtype` 的 FP_rate > 0.5。
3. 在 `stress_blind_v1` 上整体 Recall 较 `blind_val_v1 dev` 同模型下降 > 5%（即 §2.2 第 3 条门槛的对应执行口径）。
4. 任何一轮评估发现 FP 集中在 `no_fire_like_fire` 子桶内的具体子类（`sunset`、`glare`、`reflective`、`warm_object`），且样本量 ≥ 5 但 Recall < 0.5。

触发时同步把该候选及对应池在 `blind_eval_records.md` 标记 `polluted=true`；下次使用必须换 `blind_val_v2` 或新建 `stress_blind_v2`，遵循 `independent_validation_protocol.md` §2.4。

## 8. 与既有命名/资产的兼容性

- `docs/validation/STRESS_CANDIDATE_MINING_20260715.md` 已定义 `clear_flame / clear_background / small_far_fire / smoke_no_flame / smoke_with_flame` 五个一级桶，本规范在它们之上叠加 `stress_subtype` 第二段路径，避免与既有一级 `category` 字段冲突；不修改一级 `category`。
- 已有的 `data/stress_candidates/dfire_20260715/review_queue.csv`、`no_fire_like_fire` 队列（100 张高分难负）、`small_fire_hard` 队列（100 张远火）继续作为挖掘池，复核后按本文档 §4 重新分类，再决定哪些进 `stress_blind_v1`。
- 之前 `historical_plain_per_image_scores.csv` 这类"模型概率全 0"的损坏产物（见 P0 README）**禁止**作为弱标签来源；只在它能区分"源文件可读/不可读"时用于筛选。

## 9. 验收自检清单（针对本文档本身，不动数据）

- [x] 不训练：不改任何 `scripts/`、`configs/`、`runs/`、`data/training/`。
- [x] 不修改标签：未对 `blind_val_v1` / `blind_val_v2` / `stress_blind_v1` 任何 JSON/CSV 落笔。
- [x] 不调用外部数据：未启动任何下载；仅在 §5.2 给出"来源构成比例"，未实际引入样本。
- [x] 不改模型：未触及任何 `runs/` 下权重文件。
- [x] 新建文件唯一：`docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md`（即本文件）。
- [x] 给出正负样本分类树：§3.1 + §3.2。
- [x] 每类写清视觉判定标准、常见误判、人工复核规则：§4.1 + §4.2 + §4.3。
- [x] 给出压力集配额建议：§5.1 + §5.2 + §5.3。
- [x] 给出 P0 / Q1 必报指标：§6 共 10 行。
- [x] 明确哪些类别不能用弱标签自动生成：§4.4 列出 4 类。
