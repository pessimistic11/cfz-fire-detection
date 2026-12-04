# Indoor Fire Smoke Clean Builder 设计 Spec（2026-07-26）

> **失效警告（2026-08-09）**：本文实现依据中的 Indoor 类别映射已被视觉复核推翻。正确映射为 `0=fire / 1=smoke`；当前实现和主计划优先于本文旧映射文字。

> 上游裁决：
> - `docs/coordination/项目执行计划.md` §1.2 / §3.1 / §8.1.5 / §9.6 第 3 项
> - `docs/datasets/indoor_fire_smoke_intake_audit_20260721.md`（intake 完成但未做清洗）
> - `docs/datasets/indoor_fire_smoke_phash_gate_20260721.md`（pHash 替代方案讨论）
> - `docs/coordination/项目执行计划.md` §1.3（标签映射协议）
>
> 任务：把原始 5000 张 Indoor Fire Smoke（已 SHA-256 实证唯一）改造成
> `data/training/indoor_clean_train/` 的可复现训练候选 + `indoor_domain_holdout/`，
> 含 source-ID 归一化、近重复聚簇、80/20 family-group split、跨语料精确 SHA
> 检查、和 manifest SHA-256。**不**启动任何训练，不触碰 blind/lockbox/OpenFire。

## 1. 输入与输出

### 1.1 输入（只读）

- `F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke/`
  - `train/images/*.jpg` (3500) + `train/labels/*.txt` (3500)
  - `valid/images/*.jpg` (750) + `valid/labels/*.txt` (750)
  - `test/images/*.jpg` (750) + `test/labels/*.txt` (750)
  - `data.yaml`（含 `nc=2, names=['0','1']`，类别映射已由 intake §2.2 实证为 `0=smoke / 1=fire`）

### 1.2 输出（仅写入允许目录）

- `F:/AI/fire_project/datasets/indoor_clean_train/`：清洗后的训练候选目录
  - `images/`：`*.jpg`，文件名 = `<source_id>__<sha12>.jpg`
  - `labels/`：`*.txt`，文件名 = `<source_id>__<sha12>.txt`
  - `manifest.csv`：逐图元数据 + family + label(image-level)
  - `split_summary.json`：80/20 family split + 标签统计
  - `data.yaml`：YOLO/Ultralytics 兼容（`train: images` + 单一类别 `0=fire`）
  - `dedup_log.json`：被剔除样本的 `original_path / reason / cluster_id`
  - `near_dup_clusters.json`：hamming distance ≤ 4 的样本簇
  - `manifest_sha256.txt`：规范 manifest 的 SHA-256
  - `quarantine.json`：无法确认 image-level 标签的样本清单
- `F:/AI/fire_project/datasets/indoor_domain_holdout/`：80/20 的 20% holdout
  - 同上结构，但 manifest 单独标注 `split=holdout`
- `docs/datasets/indoor_clean_builder_20260726.md`：人类可读清洗报告
- `docs/coordination/indoor_clean_builder_fact_report_20260726.md`：与 leader 协调的事实报告

## 2. 七步清洗流水线（每步必须失败关闭）

### 2.1 Step 1 — SHA-256 精确去重

只读全 5000 张 jpg，按字节 SHA-256 分组。同一 SHA 保留 1 张（按 §2.6 优先级选择）；其余进 `dedup_log.json.reason=sha_duplicate`。**intake §2.3 已实证 0 重复**，但本步仍执行以保证可复现。

### 2.2 Step 2 — source-ID 归一化

从 `<原文件名>_<原扩展名>.rf.<32hex>.jpg` 中提取 source_id：
- Roboflow YOLO 导出模板 = `<原始stem>_<原始ext>.rf.<32hex>.<新ext>`
- 取 `<32hex>` 前 16 字符作为 source_id（intake 已发现 5000 张里有 3913 个唯一 source_id + 643 个多副本簇）
- 若 `<32hex>` 缺失或非 hex：抛硬错误 → 不接受原始包以外的派生文件
- 每个 image+label pair 通过 stem 配对；缺 label 抛硬错误

### 2.3 Step 3 — 视觉近重复聚簇（dHash64 + hamming ≤ 4）

复用 `scripts/build_validation_exclusion_index.py::dhash64_file`（64-bit dHash，已被 lineage datasets 验证）：
- 对全 5000 张计算 dHash64
- 单连接聚簇 hamming distance ≤ 4
- 每个簇保留 1 张 canonical（按 §2.6 优先级）
- 其余进 `dedup_log.json.reason=dhash_near_dup`
- 簇边界：`near_dup_clusters.json` 每行 = `[cluster_id, [paths]]`
- **明文声明**：plan §1.2 写的是 "DCT pHash"，但项目里只实装了 dHash64（`dhash64_file`）。
  dHash 在感知哈希层面等价性已被 lineage audit 接受，本 spec 复用 dHash64；
  不为本次重写 DCT pHash（避免为追求 spec 字面统一而引入未经验证的工具）。

### 2.4 Step 4 — 跨语料精确 SHA-256 检查

对清洗后（Step 1+2+3 后）的每个候选 image，与以下池计算精确 SHA 交集：
- 官方 train pool: `F:/AI/fire_project/datasets/fire_yolo/images/{train,val}` (880+220)
- D-Fire (如有 allowlist): 暂未配置 → 记 `not_available`
- blind_val_v1: 严格 forbid——read-only ROOT NEVER DESCEND
- stress_blind_v1: 严格 forbid
- OpenFire: 严格 forbid

交集 > 0 → 抛硬错误（与本项目任一池字节级重合视为污染，不得进入训练候选）。

### 2.5 Step 5 — 标签映射与 image-level 重构

按 plan §1.3：
- 任一 fire bbox (cls=1) 存在 → image-level `label=1`
- 仅有 smoke bbox (cls=0) 且无 fire bbox → image-level `label=0`
- 无 bbox → `quarantine.json.reason=empty_label_after_split_remap`
- YOLO 标签文件 = 只保留 fire bbox，class 重映射为 `0=fire`；smoke bbox 删除；
  smoke-only 图保留为空 label 文件。

进入 `quarantine.json` 的样本**不**进入训练候选也不进入 holdout；只作待人工复核列表。

### 2.6 Step 6 — canonical 选择优先级（同一 source_id 或 dHash 簇内）

每簇选 1 张 canonical，优先级：
1. 解码成功（pillow 能 open）
2. 标注合法（YOLO 5 字段、4 坐标 ∈ [0,1]、class ∈ {0,1}）
3. 含 fire bbox 的优先（保留 fire 知识）
4. 像素分辨率最高的优先
5. 文件字节数最大的优先
6. 文件名字典序最小（最终 tie-break）

### 2.7 Step 7 — 80/20 family-group split（确定性）

按 source_id（source-ID 归一化后的 16 字符 hex 前缀）做 group：
- 同 source_id 全部进同一 split（**禁止**跨 split）
- 算法：按 source_id 字符串排序后，按 hash(source_id + "indoor_clean_2026_07_26") % 100 < 80 决定
  - `hash` 用 Python 内置 `hashlib.blake2b(digest_size=8)`，不接受 Python `hash()`（seed 随机）
  - salt 固定为 `"indoor_clean_2026_07_26"`；改日期需重建 split
- 输出 split_summary.json 含：
  - `seed_salt`、`algorithm`、`train_count`、`holdout_count`
  - `train_source_ids[]`、`holdout_source_ids[]`（可复现哈希审计）
  - `train_fire_count`、`holdout_fire_count`、`train_smoke_count`、`holdout_smoke_count`
- 不在 dev 上选 split；split 用 source-id 哈希确定后再也不变

### 2.8 Step 8 — manifest SHA-256

manifest.csv 排序后，每行 = `relative_path,sha256,dhash64,label,source_id,family,split,imgsz,box_count`
canonical JSON（按 spec §10 规范：`sort_keys=True, ensure_ascii=False, separators=(",",":")` + LF）：
```json
{
  "schema": "indoor_clean.v1",
  "source_pool": "F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke",
  "extracted_at_utc": "2026-07-26T...",
  "counts": {"train": ..., "holdout": ..., "quarantine": ..., "total": ...},
  "train_manifest_sha256": "...",
  "holdout_manifest_sha256": "..."
}
```
`train_manifest_sha256` 是规范 JSON 后整体 SHA-256。

## 3. 安全 / 守门约束

1. **禁止写入 / 读取路径段**（与 lineage safety 层一致）：
   - `blind_val_v1` / `blind_val_v2` / `blind_val_v2_lockbox`
   - `stress_blind_v1`
   - `lockbox`
   - `openfire`
2. **OpenFire**：本 builder 仅读取 Indoor Fire Smoke；OpenFire 仅做"未命中"统计（intake 已实证），**不**扫描其内容。
3. **dev 220 / blind** 不被读取，也不被检查其 labels；cross-SHA 只看图像字节。
4. **失败关闭**：任一步骤失败（缺 label / 解析失败 / 越界 / 跨池 SHA 重合）→ 整个 builder 拒绝写入目标目录；不写半成品。
5. **可复现**：同一 source pool + 同一 salt → 同一 manifest SHA。改 salt 必须显式记录（split_summary.json.version）。
6. **idempotent**：同一输入多次运行不引入额外样本（路径固定后写入会拒绝覆盖）。

## 4. 标签 / 类别语义契约

YOLO training 阶段只会读到：
- `data.yaml: nc=1, names=['fire']`
- `labels/<source_id>__<sha12>.txt`：每行 `0 <cx> <cy> <w> <h>`（cls 全部为 0）

Qwen training 阶段（如果后续使用）读到：
- `manifest.csv: label`（image-level 0/1）
- smoke-only 图在 image-level = 0，可作为 hardneg 来源

## 5. 验收清单（完工门槛）

| # | 项 | 验证方式 |
|---|---|---|
| 1 | 全 5000 张走过 Step 1-7 | 报告 stats 字段 |
| 2 | `train ∩ holdout = ∅`（按 source_id） | split_summary.json 校验 |
| 3 | 跨语料精确 SHA-256 交集 = 0 | Step 4 输出 |
| 4 | manifest SHA-256 与 split 一致 | `manifest_sha256.txt` |
| 5 | quarantine.json 含 sample（≥1） | 存在即视为该工具正常 |
| 6 | `indoor_clean_train/images/*.jpg` 全部可被 PIL 打开 | build 时 open + close |
| 7 | 不写入 `blind_val_v1/*` `OpenFire/*` | 路径守卫验证 |
| 8 | pytest 全套 670+ passed, 9 skipped（不破现有 lineage 测试） | `pytest tests/` |
| 9 | 不修改历史权重、`EXPECTED_SHA`、`candidates_val.yaml` 等 read-only 资产 | git diff 限本 builder 文件 + report |
| 10 | 不上传、不推送、不批量暂存 | 工作流限制 |

## 6. 不在本 spec 范围

- **不**启动 YOLO / Qwen / 两阶段训练（plan §3.1 / §3.2 / §8.3）
- **不**在官方 220 dev 上评估 Indoor 模型（plan §8.4）
- **不**做 lockbox 或 stress_blind_v1 任何动作
- **不**写 OpenFire image-level 协议报告（已由 intake §2.2 实证）
- **不**重新写 DCT pHash（spec §2.3 说明）

## 7. 入口与脚本

| 文件 | 类型 |
|---|---|
| `scripts/build_indoor_clean.py` | CLI（唯一入口） |
| `scripts/indoor_clean/` package | core / sha / source_id / dhash / family / split / safety / manifest / report 模块 |
| `tests/test_indoor_clean_*.py` | 单元测试（safety / sha / source_id / dhash / family / split / manifest / cli） |
| `docs/datasets/indoor_clean_builder_20260726.md` | 人类可读报告 |
| `docs/coordination/indoor_clean_builder_fact_report_20260726.md` | 与 leader 协调的事实报告 |

CLI 用法：
```
python scripts/build_indoor_clean.py \
  --source-pool "F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke" \
  --train-out "F:/AI/fire_project/datasets/indoor_clean_train" \
  --holdout-out "F:/AI/fire_project/datasets/indoor_domain_holdout" \
  --salt "indoor_clean_2026_07_26" \
  --cross-sha-pool "F:/AI/fire_project/datasets/fire_yolo/images" \
  [--dry-run]
```

dry-run 模式：执行所有只读步骤，输出报告，但不写 train/holdout 目录。
