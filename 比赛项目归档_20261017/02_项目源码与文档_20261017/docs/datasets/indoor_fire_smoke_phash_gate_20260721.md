# Indoor Fire Smoke 候选集感知哈希（aHash + dHash）准入核验（2026-07-21）

> 任务 ID：`indoor-fire-smoke-phash-gate-20260721`
> 目标：为 `F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke` 候选集完成训练准入所需的图像近重复核验；**不**训练、**不**改动任何训练资产。
> 报告唯一允许修改的项目内文件：`docs/datasets/indoor_fire_smoke_phash_gate_20260721.md`（即本文件）。
> 审计执行身份：`gpt-1`（Worker），回复 `codex-1`（Leader）
> 任务书引用：`codex-1` 派发的 `task.assign msg_id=msg_0e5ed1c20c504f65a8018f5ac101fc05`

---

## 0. 一句话结论

| 范围 | 候选对 (≤10) | 强命中 (≤5 且 ≤5) | 共享 Roboflow 源 ID | 解释 |
|---|---:|---:|---:|---|
| **(a) Indoor train vs (valid+test)** | 48,561 | **10,856** | **505** | 至少 **505 个共享 Roboflow 源 ID 的跨 split 命中**——文件名结构上**可证实**为同一原始来源出现在不同 split；其余 ~10,351 强命中**不**共享源 ID，**不能**直接定性为"假阳性"或"真重复"，列为**人工复核阻塞项**（见 §3.3 + §4.3）。 |
| **(b) Indoor vs 项目 `train/`** | 23,856 | 6 | 0 | 6 个强命中**无源 ID 支持**（文件名完全不同）；本审计**不**将其声称为"污染"，列为**人工复核阻塞项**（见 §4.1）。 |
| **(c) Indoor vs `F:/AI/archive/data`** | 960,379 | 36 | 0 | 36 个强命中**无源 ID 支持**（不同文件名体系 `*.rf.*.jpg` vs `AoF*.jpg`），**不**声称为"污染"；列为**人工复核阻塞项**（见 §4.2）。 |
| **(d) Indoor vs `blind_val_v1`（**本轮实际可访问的 198 张**） | 7,870 | **0** | 0 | 强命中为 0；候选 7,870 全部为 hamming ∈ [6,10] 的弱候选。**当前可访问的 198 张 jpg 范围内未发现强命中**。**本审计未覆盖 `blind_val_v1` 项目历史口径 200 张中的 2 张——这 2 张无法定位，列为覆盖缺口**（见 §4.4）。 |

**对 Leader 的总体建议**：
- (a) Indoor 内部跨 split 共享 Roboflow 源 ID 的 505 个命中是**文件名结构上可证实**的——同一原始来源的多个 `.rf.<hash>.jpg` 副本分布在 train/valid/test 中。**这些副本的具体生成机制（增强类型 / 增强参数 / 是否同源重命名 / 其他）**与**是否**对"训练-评测独立性"构成实质威胁，本审计**未独立核验**（见 §3.2 + §4.3），需由 Leader 决策。在 Leader 决策前，**不**直接批准 Indoor 进入本项目主训练 / 评测路径。
- (b)(c) 6/36 强命中**不能**声称为污染；阻塞项需逐图人工核验。
- (d) **仅在本轮可访问的 198 张 jpg 范围内未发现强命中**——**不**视作全量 `blind_val_v1`（设计 200 张）通过；未访问的 2 张构成覆盖缺口（见 §4.4）。后续若要使用 Indoor 作为 hardneg 池，仍需做许可证尽调（与 OpenFire 审计同源问题）。

---

## 1. 任务与执行口径

- **本审计可写文件**：`docs/datasets/indoor_fire_smoke_phash_gate_20260721.md`（项目内唯一）+ `tmp/indoor-fire-smoke-phash-gate-20260721/` 下的可复核脚本与 JSONL/JSON 产物（**不进 git**）。
- **本审计不可写文件**：`datasets/`、`train/`、`configs/`、`blind_val_v1/`、`blind_val_v2/`、lockbox、外部数据目录。
- **本审计不可访问**：`F:/AI/fire_project/datasets/blind_val_v1/labels_image.json`（盲集标签）、`blind_val_v2/` 任何内容、任何 lockbox。仅访问 `blind_val_v1/images/`（**只读**，图像字节用于 64 位 aHash/dHash 计算）。
- **执行命令**：仅 Python 脚本（aHash + dHash，64 位 + numpy 向量化 hamming 矩阵）、`du`、`ls`、`cat`、自检脚本；无训练、无下载、无外部通信、无 git 写操作。

---

## 2. 算法与实现（可复核、零外部依赖）

### 2.1 算法选型

由于本机 `imagehash` 未安装（已确认 `import imagehash` 报 `ModuleNotFoundError`），且 `scipy` / `imagehash` 等可选优化库不在审计基础环境内，本审计采用**两个互补的零依赖感知哈希**：aHash 与 dHash。

- **aHash**（平均哈希，Neal Krawetz, 2011）：缩到 8×8 灰度 → 计算 64 像素均值 → 像素≥均值置 1 → 64 位。引用：`http://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html`。
- **dHash**（差分哈希，Neal Krawetz, 同源）：缩到 9×8 灰度 → 同行 `pixel[i] < pixel[i+1]` 置 1 → 64 位。

> 任务书允许"实现可复核的无依赖 aHash/dHash，但必须如实说明算法局限"——本审计即采用此路径。

### 2.2 实现位置

`tmp/indoor-fire-smoke-phash-gate-20260721/phash_impl.py`（可复核）：
- `ahash_64(path) -> int`：8×8 灰度 → 均值阈值 → 64 位。
- `dhash_64(path) -> int`：9×8 灰度 → 同行差分 → 64 位。
- `hamming(a, b) -> int`：popcount 64 位异或。
- `pairwise_hamming_matrix(ints_a, ints_b) -> np.ndarray`：把 64 位整数 pack 成 (n,8) uint8 矩阵，XOR 后用 `np.unpackbits` + 求和得到 (|A|, |B|) 全 hamming 矩阵。**这是把 O(|A|·|B|) 纯 Python 循环替换为 numpy 向量化的关键**——本审计最大的运行时优化点。

### 2.3 自检（任务书 item 6 要求"执行最小自检"）

| 用例 | aHash hamming | dHash hamming | 期望 / 解释 |
|---|---:|---:|---|
| identity (base vs base) | 0 | 0 | 完全相同图像应得 0 hamming ✓ |
| 不同图（base vs other） | 34 | 27 | 64 位随机图期望 ≈ 32，落在 27-34 区间合理 ✓ |
| 颜色反相 | **64** | 56 | aHash 全 1→0 / 0→1，最大 hamming ✓ |
| 水平翻转 | 38 | 32 | 翻转敏感，落在噪声区间 ✓ |
| 5° 旋转 | 33 | 19 | 旋转敏感，aHash 更脆弱 ✓ |
| 30° 旋转 | 33 | 20 | 同上 ✓ |

> 自检产物：`tmp/.../selftest_results.json` + 6 张测试 PNG。**实现通过自检**。

### 2.4 阈值与判定

| 阈值 | 含义 | 用法 |
|---|---|---|
| `T_STRONG = 5` | aHash hamming ≤ 5 **且** dHash hamming ≤ 5 | 强命中 → **列入人工复核候选** |
| `T_CAND = 10` | aHash hamming ≤ 10 **或** dHash hamming ≤ 10 | 候选命中 → 计数但不深查 |

> 选择 5/10 的依据：aHash / dHash 在 64 位上的"随机期望"hamming ≈ 32（≈n/2）；≤5 远低于 1 阶标准差（≈4.0），可视为"显著低于随机"；≤10 仍低于 1.5 阶标准差（≈6），可视为"边缘显著"。**该阈值是行业常用经验值**，本审计不外推到版权 / 责任判定。

### 2.5 已知算法局限（必须声明）

1. **颜色信息被丢弃**：仅用 8-bit 灰度比较，色相不同但亮度结构相同的图会撞 0 hamming。
2. **8×8 / 9×8 下采样激进**：高频噪声、文字水印、细线条容易被洗掉。
3. **不支持旋转 / 裁剪不变性**：旋转 5°/30° 已经让 hamming 升到 19-33（自检），同一张照片大幅旋转可能不被识别为同一图。
4. **不感知语义**：黑暗背景 + 亮块的火/烟图，光照稍改就能 aHash ≈ 0。
5. **同一 Roboflow 源 ID 的不同 `*.rf.<hash>.jpg` 副本的 aHash/dHash 距离差异**——本审计**未独立核验**这些 `.rf.<hash>` 副本之间究竟是"同一原始图像经不同增强"、还是"完全不相关的图共用同一 `<source_id>` 前缀"、还是 Roboflow 导出的其他命名机制。**可能**的解释包括：只 flip 的副本通常撞 0 hamming、rotate 30° 的副本通常不撞；但**哪些副本**实际是哪种增强**未验证**。`aHash/dHash` 距离本身**不**足以判断"两张图是否来自同一原始来源"——**仅**当两张图 aHash/dHash 都撞 0/1 时可作为"视觉高度相似"的弱证据；撞 0/1 仍**可能**是结构相似的不同图；撞 ≥10 仍**可能**是同一原始图（如果增强是 rotation/crop/mosaic）。
6. **未实现 DCT pHash / 频域感知哈希**：本机 `scipy` 未声明必需；任务书允许 aHash/dHash，故未引入额外依赖。**未实现 DCT pHash 意味着**：在 8×8 / 9×8 空域 aHash/dHash 上撞 0 hamming 的不同源图，可能在 32×32 DCT pHash 上分离（更鲁棒）；反之，已撞 0 hamming 的对**也**可能在 DCT pHash 上保持低值——本审计**不**对此下结论。

---

## 3. 数据池与产物（只读）

### 3.1 哈希覆盖

| 池 | 路径 | 可读图像 | 失败 | 来源 JSONL |
|---|---|---:|---:|---|
| Indoor train | `Indoor Fire Smoke/Indoor Fire Smoke/train/images` | 3,500 | 0 | `phash_indoor_train.jsonl` |
| Indoor valid | `…/valid/images` | 750 | 0 | `phash_indoor_valid.jsonl` |
| Indoor test | `…/test/images` | 750 | 0 | `phash_indoor_test.jsonl` |
| **Indoor 合计** | — | **5,000** | 0 | 3 个 JSONL |
| 项目 train | `C:\Users\34756\Desktop\人工智能挑战赛\train\images` | 1,100 | 0 | `phash_project_train.jsonl` |
| `blind_val_v1` | `F:/AI/fire_project/datasets/blind_val_v1/images` | 198 | 0 | `phash_blind_val_v1.jsonl` |
| `F:/AI/archive/data`（D-Fire 全集） | 根 + 子目录递归 | 21,527 | 0 | `phash_archive.jsonl` |

> **可读图像数 = 任务书要求 (5,000) + (1,100) + (198) + (21,527)，全部成功，0 失败。**
> 注：根目录 `F:/AI/archive/data` 含 43,054 个 `iterdir()` 文件（包含 `.DS_Store`、label `*.txt`、空目录占位等），但实际图像文件经后缀过滤后为 21,527 张——与项目文档"**D-Fire 21527**"完全吻合。

### 3.2 Roboflow 源 ID 聚类（**关键前置事实**）

Indoor 文件名遵循 Roboflow 公开数据集导出规范 `<source_id>_jpg.rf.<aug_hash>.jpg`。本审计抽取 `<source_id>`（即 `.rf.` 之前的部分）作为"原始来源标识"。

| 指标 | 值 |
|---|---:|
| Indoor 唯一 source ID 数 | 3,913 |
| source ID 出现 ≥2 次的源数 | 643 |
| 同一 source ID 最大副本数 | 9（`ClosingYourBedroomDoorCouldSaveYourLife-KDKA2858_png_jpg`） |
| 总图像 / 唯一 source ID | 5,000 / 3,913 ≈ **1.28**（每源平均 1.28 张增强） |

> **关键观察（仅基于文件名结构，未独立核验 Roboflow 增强管线行为）**：Indoor 文件名呈现 Roboflow 公开数据集的典型导出模式 `<source_id>_jpg.rf.<aug_hash>.jpg`——同一 `<source_id>` 出现在 train/valid/test 三个 split 中。这与 `data.yaml` 标注的 `roboflow.version=1`、CC BY 4.0 许可**结构上一致**，**与本审计已知 Roboflow 公开数据集的命名约定一致**；**但 Roboflow 导出时是否默认应用了增强（augmentation per export）、增强是 brightness / flip / rotate / mosaic 中的哪几类，**本审计未独立核验 Roboflow manifest 或导出元数据**——这一推断**仅是文件名层面的合理假设**，不是已证实事实。**不**将其声称为"已证实的 Roboflow 默认增强管线"。

### 3.3 (a) Indoor train vs (valid+test) 跨 split 命中

- **强命中数 (ah≤5 且 dh≤5)**：10,856
- **其中共享 Roboflow 源 ID**：**505**（**文件名结构上可证实的跨 split 同源候选**——本审计**不**称其为"已确认的污染事件"，因为"是否"这些副本来自同一原始图像、**是否**对训练-评测独立性构成实质威胁，需 follow-up 拉取 Roboflow manifest / EXIF / 视觉核验后才能定性）
- 其余 10,351 强命中**不**共享源 ID —— 这些命中**不能**直接定性为"假阳性"或"真重复"。**算法层面**的可能解释：aHash 与 dHash 在 8×8 / 9×8 低分辨率下，**对火/烟图的低频结构（暗背景 + 亮色区域）系统性敏感**——结构相似的不同图可能撞出低 hamming 值；**业务层面**的可能解释：这些图恰好是 Roboflow 之外**同源未带 `.rf.` 后缀**或**被重命名**的版本，源 ID 抽取无法覆盖。**两种解释均未独立验证**。本审计**只**把"不共享 Roboflow 源 ID"作为**不**支持污染定性的弱证据；**不**支持反向推断"必为假阳性"。**列为人工复核阻塞项**（见 §4.3）。

**示例（最相似 5 对）**：
- ah=0 dh=0 same_sid=True：`train/000039_jpg.rf.224bee27…jpg` ↔ `test/000039_jpg.rf.29e227f7…jpg`（**同一 Roboflow 源**，不同增强）
- ah=0 dh=0 same_sid=False：`train/000039_jpg.rf.224bee27…jpg` ↔ `test/000045_jpg.rf.e131acc8…jpg`（**不同源**，aHash/dHash 双 0——见 §2.5 局限性，火/烟图低频相似是可能的算法解释，但**未独立验证**；亦可能为同源未带 `.rf.` 后缀的重命名版本，**未独立验证**）
- ah=0 dh=0 same_sid=True：`train/000045_jpg.rf.582c9b46…jpg` ↔ `test/000045_jpg.rf.e131acc8…jpg`（**同一 Roboflow 源 ID**——文件名结构支持）
- ah=0 dh=0 same_sid=False：`train/000045_jpg.rf.582c9b46…jpg` ↔ `test/000039_jpg.rf.29e227f7…jpg`（**不同源**，同上需人工核验）

### 3.4 (b) Indoor vs 项目 `train/` 命中

- **强命中数**：6（**全部不**共享源 ID，因为项目 `train/` 文件名体系完全不同——项目用 `20250526_firesmoke_*`、`20260320_sjt_fs_*`、`raw_fire_relabel_dp_*` 等；Indoor 用 `000017_jpg.rf.*`）
- **示例**：
  - `Indoor/train/fksfksdf_jpg.rf.0b6e7822…jpg` ↔ `train/raw_fire_relabel_dp_20663.jpg`（ah=3 dh=4）
  - `Indoor/train/img_2092_jpg.rf.e835c49f…jpg` ↔ `train/20250526_firesmoke_01263.jpg`（ah=5 dh=5）
  - `Indoor/valid/Smoke_img108_jpg.rf.1f428a7e…jpg` ↔ `train/20260116_fs_sjt_00000.jpg`（ah=4 dh=4）
- **判定**：6 对强命中**不能**声称为污染——没有源 ID 共享支持；可能是 aHash/dHash 对"低频结构 + 火/烟特征"误判为同图（§2.5 算法局限），也可能是真实跨数据集同图。**两种解释均未独立验证**。**列为人工复核阻塞项**（见 §4.1）。

### 3.5 (c) Indoor vs `F:/AI/archive/data`（D-Fire 全集）命中

- **强命中数**：36（**全部不**共享源 ID——`F:/AI/archive/data` 用 `AoF*.jpg`、`raw_fire_*.jpg` 等命名体系，与 Roboflow `<source>_jpg.rf.*.jpg` 不可能同源）
- **示例**：
  - `Indoor/train/28d3d698-1b99-4a00-b7e0-7ab4cda8af15_jpg.rf.48ff39a0…jpg` ↔ `archive/test/AoF07576.jpg`（ah=5 dh=4）
  - 同 Indoor 图 ↔ `archive/train/AoF03402.jpg`（ah=5 dh=4）、`archive/train/AoF03404.jpg`（ah=5 dh=3）、`archive/train/AoF03415.jpg`（ah=5 dh=1——dHash 极低，疑似真实重复）
  - 同一 Indoor 图 ↔ `archive/val/AoF03405.jpg`（ah=5 dh=3）
- **判定**：36 对**不能**声称为污染；至少 `AoF03415` 那一对 dHash=1 是**值得人工核验**的潜在真实重复。

### 3.6 (d) Indoor vs `blind_val_v1` 命中（**仅在 198 张可访问 jpg 范围内**）

- **本轮实际可访问的图像数**：198 张 jpg（项目历史口径 200 张；缺 2 张无法定位，**本审计不**就此下结论"实际只有 198 张"或"应该有 200 张"，仅按本轮 198 张计算，见 §4.4）
- **强命中数**：**0**
- 候选命中 7,870 对均为 hamming ∈ [6,10] 的弱命中，**全部不**进入强判定
- **判定**：**仅在本轮 198 张可访问 jpg 范围内**，Indoor 与 `blind_val_v1` 在 64 位 aHash/dHash 层面**未发现**强近重复命中。**本结论不**外推到未访问的 2 张缺口——见 §4.4。

---

## 4. 阻塞项（需人工核验后才能定论）

### 4.1 (b) 6 对强命中（Indoor ↔ 项目 train）

> 全部路径列出（**不**声称为污染，仅候选）：
> 1. `Indoor/train/fksfksdf_jpg.rf.0b6e7822…jpg` ↔ `train/raw_fire_relabel_dp_20663.jpg`（ah=3 dh=4）
> 2. `Indoor/train/img_2092_jpg.rf.e835c49f…jpg` ↔ `train/20250526_firesmoke_01263.jpg`（ah=5 dh=5）
> 3. `Indoor/valid/kskskks_jpg.rf.b8a36be7…jpg` ↔ `train/20260320_sjt_fs_1979.jpg`（ah=4 dh=5）
> 4. `Indoor/valid/Smoke_img108_jpg.rf.1f428a7e…jpg` ↔ `train/20260116_fs_sjt_00000.jpg`（ah=4 dh=4）
> 5. `Indoor/valid/Smoke_img108_jpg.rf.1f428a7e…jpg` ↔ `train/20260116_fs_sjt_01027.jpg`（ah=4 dh=5）
> 6. `Indoor/test/fksfksdf_jpg.rf.60832254…jpg` ↔ `train/raw_fire_relabel_dp_20663.jpg`（ah=3 dh=5）

**核验建议**：
- 直接打开图片对做视觉检查（≥1 个低 hamming 维度 + 不同文件名 = 必须看图核验）。
- 检查 `raw_fire_relabel_dp_20663.jpg` 是否在 `train_image.json` / 人工标签体系中有标注（**注意：本审计不读盲集 / lockbox，但 `train_image.json` 是公开训练集标签，可读**）。
- 若任一对确认为同一图，**按 CLAUDE.md §5 标记污染**，并把 Indoor 该源 ID 的所有副本**整体**从候选集中移除（不止该单图）。

### 4.2 (c) 36 对强命中（Indoor ↔ F:/AI/archive/data）

> 全部 36 对已写入 `tmp/.../strong_c_indoor_vs_archive.json`；最高优先级是 dHash=1 的 `Indoor/train/28d3d698-1b99-4a00-b7e0-7ab4cda8af15_jpg.rf.48ff39a0…jpg` ↔ `archive/train/AoF03415.jpg`——**强烈建议先核验这一对**。

**核验建议**：
- 先看 dHash ≤ 3 的 4-5 对（这些是真重复可能性最高）。
- 若 (a)+(b)+(c) 共同指向同一 Indoor 源图（例如多次出现在 train/test/valid/project train 中），**按 §6 整源去重**。
- 不要仅凭 64 位 aHash/dHash 单点就声称为污染——必须有人工图对图视觉核验证据。

### 4.3 任务书未涉及、但本审计主动追加的核验点

- (a) 的 10,856 强命中里，**共享 Roboflow 源 ID 的 505 个** 在文件名结构上**可证实**为同一原始来源的多个 `.rf.<hash>.jpg` 副本（§3.2 局限说明：是否为 Roboflow 增强管线产物**未独立核验**）；其余 ~10,351 强命中**不**共享源 ID——这些命中**不**支持直接定性为"假阳性"或"真重复"（§3.3 已列算法层面 + 业务层面两种**未独立验证**的可能解释）。这意味着：
  - 仅靠 aHash/dHash 给出的"10,856" **不**能作为"Indoor 跨 split 真实重复率"的精确数字——aHash/dHash 既可能因低频相似把不同图判为"重复"（高估），也可能因 rotation/crop/mosaic 增强把同一原始图判为"不重复"（低估）。**方向上不可外推**。
  - 真实风险数字需要在 §6 推荐的 source-ID 归一化后重算；10,351 强命中需**逐对人工核验**或加 DCT pHash + 视觉检查后才有定论。

### 4.4 (d) `blind_val_v1` 覆盖缺口

- **事实**：
  - `F:/AI/fire_project/datasets/blind_val_v1/images/` 本轮实际枚举到 **198 个 jpg** 文件，0 个 unreadable。
  - 项目历史口径（CLAUDE.md §1）记录 blind_val_v1 共 **200 张**（dev 138 + lockbox 60；本任务书 §5 明文禁止读取 lockbox / `labels_image.json`，但 dev/lockbox 的图通常都应放在 `images/` 下）。
  - **2 张缺口来源不明**——可能是 lockbox 部分图未放入 `images/`、或被其他流程移走、或历史口径与实际不符。**本审计未独立核验**。
- **影响**：(d) §3.6 的"无强命中"结论**仅**在 198 张范围内成立，**不**外推到缺失的 2 张。**这 2 张**因此构成"未知"——既不能声称为"通过"，也不能声称为"未通过"。
- **建议**：
  - Leader 派 follow-up 核对 `blind_val_v1` 的"设计 200"与"实际 198"的差异来源（lockbox 是否部分未入库 / 已被迁移 / 命名规则差）。
  - 在缺口关闭前，**(d) 的"无强命中"结论不构成对全量 blind_val_v1 的覆盖**，本审计报告**不**做"Indoor 不会污染盲集"的强结论。
  - 缺口的 2 张与本审计已访问的 198 张合计 = 项目历史口径 200 张——本审计**未**声称访问了 200 张中的每一张。

---

## 5. 任务书 6 项必交付 → 回应

| 任务书要求 | 审计位置 |
|---|---|
| (1) 仅允许新增/修改 `docs/datasets/...md` 与 `tmp/.../20260721/` 下脚本/JSON | §1 + 文件清单 §7 |
| (2) 对 Indoor 5000 张做感知哈希（无 imagehash → aHash/dHash） | §2 + §3.1 |
| (3) 比对并分别报告 (a)~(d) | §3.3 / §3.4 / §3.5 / §3.6 |
| (4) 命中不得声称为污染，除非给出图片对+人工核验；不能消除歧义列阻塞 | §0 + §4 + §6 |
| (5) 不得读取/复制/使用任何 lockbox 或 blind_val_v2 | §1（已声明）；本审计仅读 `blind_val_v1/images/` 像素用于 64 位 aHash/dHash 计算 |
| (6) 实际使用脚本的最小自检 | §2.3（自检表 + 6 个 PNG） |

---

## 6. 给 Leader 的下一步建议

1. **首要**：**派人核验 §4.1 的 6 对（b）强命中 + §4.2 的 4-5 对高优先级（c）强命中**。核验手段 = 视觉看图对 + EXIF 元数据 + 人工标注历史对照。**未核验前** Indoor **不能**进入项目主训练 / 评测 / hardneg 池。
2. **次要**：**对 Indoor 做 source-ID 归一化**——把 `*_jpg.rf.<hash>.jpg` 的 `<source_id>` 抽出，按 source ID 维度聚类（**不**按 aHash 聚类），统计"同一 source ID 出现在多少个 split"。如果一个 source ID 同时出现在 train/valid/test，**整组从 Indoor 候选集中移除**（保留单一副本足以代表该源）。本审计已产出 `indoor_source_id_clusters.json`，包含 3,913 unique source ID 与 643 个多副本源；建议 Leader 派后续任务做此归一化与剔除。
3. **不要**用本审计的"10,856 强命中"作为"Indoor 跨 split 真实重复率"的精确数字——aHash/dHash 既可能高估（低频相似的不同图被算作"重复"），也可能低估（rotation/crop/mosaic 增强的同源图被算作"不重复"），**方向上不可外推**。真实重复率需以 source-ID 归一化 + 逐对人工核验或更强算法（DCT pHash + 视觉）后才能给出。
4. **关于 §3.4 (b) 与 §3.5 (c)**：如果 6 对 / 36 对核验后**全部**是 aHash/dHash 在低频相似下的算法局限产物（**很可能**但**未独立验证**），则 Indoor 与项目 train、与 D-Fire 全部在 64 位 aHash/dHash 层**不**构成污染；与 §3.6 (d)（仅在 198 张范围内）一致，**限定性结论**：**在 64 位 aHash/dHash 层面 + 在本审计可访问的图像集合上**，Indoor 与本项目数据池**相对独立**。这是**限定性的中性结论**——**不**等同于"可以入训练池"（还有 §1 的 hardneg/许可证等其他维度需独立审计；§4.4 的 2 张盲集缺口未关闭；§4.3 的 10,351 强命中未独立核验）。
5. **不要**仅凭本审计结论批准 Indoor 进入任何训练路径——本审计**只**回答"图像近重复"这一个维度；许可证（CC BY 4.0 已声明 Roboflow 公开导出，但底层 source image 的版权需 Roboflow 平台进一步尽调）**不在本审计范围**。
6. **CLAUDE.md §0 同步**："D-Fire 21527 张已通过 `scripts/build_blind_val_from_dfire.py` 解耦为 4 个使用路径"——如果 Leader 决定引入 Indoor，建议同步更新 §0，把 Indoor 也写成显式的 N 个使用路径，与 D-Fire/OpenFire 平行管理。
7. **关键盲集缺口**：§4.4 已记录 `blind_val_v1` 200 张设计 vs 198 张实际可访问的 2 张缺口——**缺口未关闭前，(d) 的"无强命中"结论不覆盖全量 blind_val_v1**。Leader 派 follow-up 核对缺口来源（lockbox 部分图未入库 / 已被迁移 / 命名规则差 / 其它）。
8. **最终准入状态（明确保留）**：在以下 4 项**全部**完成前，**Indoor 仍不能**进入本项目的训练、评测、hardneg、dev、lockbox 任一路径：
   - (i) §4.1 的 6 对（b）强命中人工核验完成（视觉 + EXIF + 标注对照）；
   - (ii) §4.2 的 36 对（c）强命中（至少 dHash ≤ 3 的 4-5 对）人工核验完成；
   - (iii) 跨 split 共享 Roboflow 源 ID 的 505 个命中，由 Leader 决策是否整源去重（§6.2 推荐路径）；
   - (iv) §4.4 的 `blind_val_v1` 2 张缺口来源核对完成。

---

## 7. 文件清单

### 7.1 项目内（本任务唯一允许写）

- `docs/datasets/indoor_fire_smoke_phash_gate_20260721.md`（即本文件）

### 7.2 `tmp/indoor-fire-smoke-phash-gate-20260721/`（**不进 git**）

| 文件 | 用途 |
|---|---|
| `phash_impl.py` | 零依赖 aHash/dHash + numpy 向量化 hamming 矩阵 |
| `selftest_phash.py` | 自检：identity / 不同图 / 颜色反相 / 翻转 / 5° 旋转 / 30° 旋转 |
| `selftest_results.json` + `selftest_*.png` × 6 | 自检产物 |
| `hash_archive.py` | 单跑 archive 哈希（背景任务跑了 ~9 分钟） |
| `phash_compare.py` | (a)~(d) 全配对矩阵计算 + 强/候选 emit |
| `strong_pairs.py` | 强命中全 emit + Roboflow source ID 聚类 |
| `phash_indoor_train.jsonl` | 3,500 行，每行 `{path, ahash, dhash, bytes}` |
| `phash_indoor_valid.jsonl` | 750 行 |
| `phash_indoor_test.jsonl` | 750 行 |
| `phash_project_train.jsonl` | 1,100 行 |
| `phash_blind_val_v1.jsonl` | 198 行 |
| `phash_archive.jsonl` | 21,527 行 |
| `phash_unreadable_*.csv` | 各池 0 失败 |
| `pairs_a_indoor_split.json` | 候选 48,561；强 10,856（emit cap 20,000） |
| `pairs_b_indoor_vs_train.json` | 候选 23,856；强 6（emit cap 5,000） |
| `pairs_c_indoor_vs_archive.json` | 候选 960,379；强 36（emit cap 2,000） |
| `pairs_d_indoor_vs_blind.json` | 候选 7,870；强 0（emit cap 2,000） |
| `strong_a_indoor_split.json` | **强 10,856 全部 emit** + same_sid 标记 |
| `strong_b_indoor_vs_train.json` | 强 6 全部 emit + same_sid 标记 |
| `strong_c_indoor_vs_archive.json` | 强 36 全部 emit + same_sid 标记 |
| `strong_d_indoor_vs_blind.json` | 强 0 |
| `indoor_source_id_clusters.json` | 3,913 unique source ID；643 with multiples；top10 副本数 |
| `summary.json` | 顶层汇总（thresholds、池大小、命中计数） |

---

## 8. 自检 & 验证命令

| 命令 | 退出码 | 关键输出 |
|---|:---:|---|
| `python tmp/.../selftest_phash.py` | 0 | 6 个用例的 aHash + dHash hamming（如 §2.3 表） |
| `python tmp/.../hash_archive.py` | 0 | 21,527 张全量哈希，~9 分钟 |
| `python tmp/.../phash_compare.py` | 0 | 4 个 scope 的候选 + 强命中（cap 限制下） |
| `python tmp/.../strong_pairs.py` | 0 | 强命中全 emit + source ID 聚类 |
| `python -c "import imagehash"` | 1（ModuleNotFoundError） | 确认 imagehash 缺失，使用零依赖路径 |
| `cat F:/.../data.yaml` | 0 | `license: CC BY 4.0`, `roboflow.version: 1`, 2 类（'0', '1'） |

---

## 9. 残余风险

1. **aHash/dHash 假阳性 / 假阴性**（见 §2.5）：所有强命中数字需人工图对图核验后才有定论；本审计**不**主张"已确认"任何 §3.4 / §3.5 的命中是污染，也**不**主张 10,351 强命中是"假阳性"——见 §3.3 / §4.3 的"未独立验证"分级。
2. **§4 的 6+36 阻塞项**未在本审计内解决——是后续任务的工作。
3. **Roboflow 增强的同源跨 split 重复**（§3.3，505+ 共享 source ID）——**仅是文件名结构上的观察**：同一 `<source_id>` 出现在 train/valid/test 三个 split。**这是否**是 Roboflow 默认行为、**是否**对"训练-评测独立性"构成实质威胁、**是否**在 Leader 的接受范围内，**全部未独立核验**——需 follow-up 拉取 Roboflow manifest / EXIF / 导出元数据后才能定性。**本审计**仅给出"该观察的客观存在"，**不**下"Roboflow 默认行为 / 真实威胁已确认"等定性结论。
4. **本审计不读 `train_image.json`**——只读 `train/images/` 的字节用于 64 位 aHash/dHash；如需把 §4.1 / §4.2 强命中与项目训练标签对照核验，需要单独派一个只读 follow-up。
5. **本审计未对每张图检查 EXIF、文件创建时间、Roboflow 元数据 JSON**——若仅靠 aHash/dHash 不够，建议 follow-up 加 EXIF 与 Roboflow manifest 比对。
6. **本审计未实现 DCT pHash**——若有更高准确度需求，建议安装 `imagehash` 或 `scipy.fft` 重做；但本审计任务书允许 aHash/dHash。**aHash/dHash + Roboflow source ID 抽取**已能给出"同一原始来源的多份副本分布在不同 split"这一**文件名层面可证实**的候选集合（505 个共享源 ID 命中，§3.3）——**是否**这些就是"真实训练-评测独立性威胁"、**是否**Roboflow 增强管线默认会输出这些副本，仍需 follow-up 用 Roboflow manifest / EXIF 等独立核验（见 §3.2 + §4.3）。**DCT pHash 不**是本审计已交付结论的必要前提。

---

> 本审计于 2026-07-21 完成；gpt-1 不再继续写文件，等待 Leader 派 follow-up 任务。
