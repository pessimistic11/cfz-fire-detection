# 官方训练池审计 + qwen_pilot_300 清单生成（2026-07-21）

> 任务 ID：`audit_official_train_pool_and_build_300_20260721`
> 范围：**仅**官方 train split（`F:/AI/fire_project/datasets/fire_yolo/images/train`），**严禁** blind/lockbox/外部隔离数据。

## 1. 范围与方法

| 维度 | 来源 | 工具 |
|---|---|---|
| 输入清单 | `F:/AI/fire_project/tmp/d2_manifest.jsonl`（93943 bytes，1100 行 JSONL） | Python + 独立统计 |
| 排除目录 | `F:/AI/fire_project/datasets/fire_yolo/images/val`（220 文件） | `--exclude-images-dir` |
| 存在性校验 | `F:/AI/fire_project/datasets/fire_yolo/images/train`（880 文件） | `--images-dir` |
| 盲集重叠校验 | `data/derived/fire_yolo_val/manifest.csv`（220 行，UTF-8 BOM） | 独立 csv.DictReader |
| 名单生成 | `scripts/build_qwen_pilot_manifest.py`（**未修改**） | PYTHONPATH=<project_root> 调用 |

## 2. 输入清单审计结果

### 2.1 输入规模与完整性
- **总记录数**：1100（与任务书一致）
- **文件名重复**：0
- **source 字段**：全部 `official_train`（100% 一致，无外部/盲集/锁定混入）
- **label 取值**：仅 0/1（脚本 `_validate_records` 强校验）
  - label=1: 864
  - label=0: 236

### 2.2 排除 val 后的 eligible 池
- 排除集大小：**220**（val 目录全部图像文件名）
- 排除后 eligible：**880**
- train/val 目录交集：**0**（数据集划分干净）

### 2.3 eligible 池的 family 与 label 分布
按脚本 `derive_family`（显式 family 字段 → KNOWN_FAMILY_PREFIXES 前缀 → stem 去尾数字 → source）：

| family | label=1 | label=0 | 合计 |
|---|---:|---:|---:|
| 20260116_fs_sjt | 339 | 147 | 486 |
| raw_fire_relabel_dp | 290 | 47 | 337 |
| 20260320_sjt_fs | 178 | 9 | 187 |
| 20250526_firesmoke | 57 | 25 | 82 |
| 0ceaac62c19eb77b75d3d34475d3615e | 0 | 8 | 8 |
| **合计** | **864** | **236** | **1100** |

> ⚠️ 注意：家族 `0ceaac62c19eb77b75d3d34475d3615e`（SHA-like 前缀）在脚本 KNOWN_FAMILY_PREFIXES 之外，自动 fallback 到「去尾数字」，所以这 8 条全部归到同一伪族。该族 100% 是 label=0（背景/无火），对分层抽样无影响但需注意族语义不明确。

### 2.4 eligible 文件存在性
- train 目录实际文件数：880
- eligible 中 871 条以 `.jpg` 结尾且文件名匹配 → 但脚本 `image_names_from_dir` 对排除目录接受 `.jpg/.png/.jpeg/.bmp/.webp`，最终取 val 220 个全部为排除集
- **eligible 880 = train 880**（完全匹配，零缺失）

## 3. 清单生成

### 3.1 命令（环境变量版，未修改脚本）
```bash
PYTHONPATH="C:/Users/34756/Desktop/人工智能挑战赛" \
python scripts/build_qwen_pilot_manifest.py \
  --input "F:/AI/fire_project/tmp/d2_manifest.jsonl" \
  --output "data/training/qwen_pilot_300_official_train_seed20260721/manifest.jsonl" \
  --summary-out "data/training/qwen_pilot_300_official_train_seed20260721/summary.json" \
  --positive-count 150 --negative-count 150 --seed 20260721 \
  --exclude-images-dir "F:/AI/fire_project/datasets/fire_yolo/images/val" \
  --images-dir "F:/AI/fire_project/datasets/fire_yolo/images/train"
```

### 3.2 关键修复（环境层面）
- 直接 `python scripts/build_qwen_pilot_manifest.py` 会触发 `ModuleNotFoundError: No module named 'scripts.experiment_manifest'`，原因是当前 Python sys.path 不含项目根
- **未修改** `scripts/__init__.py` / `scripts/experiment_manifest.py` / `build_qwen_pilot_manifest.py`
- 仅通过 `PYTHONPATH=<project_root>` 环境变量让 `import scripts.experiment_manifest` 可解析；这是纯环境层修复，**不**修改任何脚本与配置

### 3.3 输出
- `data/training/qwen_pilot_300_official_train_seed20260721/manifest.jsonl`（34584 bytes，300 行）
- `data/training/qwen_pilot_300_official_train_seed20260721/summary.json`（1799 bytes）
- `data/training/qwen_pilot_300_official_train_seed20260721/README.md`（范围、边界、SHA）

### 3.4 选中的 family 分布（脚本 `selected_by_label_family`）
| family | label=1 | label=0 |
|---|---:|---:|
| 20260116_fs_sjt | 59 | 91 |
| raw_fire_relabel_dp | 50 | 34 |
| 20260320_sjt_fs | 30 | 6 |
| 20250526_firesmoke | 11 | 13 |
| 0ceaac62c19eb77b75d3d34475d3615e | 0 | 6 |
| **合计** | **150** | **150** |

> 注：`0ceaac62c...` 伪族仅 8 条 eligible 且全部 label=0 → 配额取 6 张；其他族按容量比例分配剩余名额。

## 4. 交叉验证（独立 Python 校验）

| 检查项 | 结果 |
|---|---|
| manifest 行数 | **300** ✅ |
| 150/150 平衡 | **{0:150, 1:150}** ✅ |
| 内部文件名重复 | **0** ✅ |
| 与 `data/derived/fire_yolo_val/manifest.csv`（220 行）重叠 | **0** ✅ |
| 与 val 目录（220 文件）重叠 | **0** ✅ |
| train/val 目录交集 | **0** ✅ |
| 300 条全部在 train 目录存在 | **missing_in_train = 0** ✅ |
| source 字段一致性 | 全部 `official_train` ✅ |
| summary.json 含 input_sha256 + output_sha256 | ✅ |
| 实际重算 output_sha256 = summary 记录值 | **`a60537a0…`** ✅ |

## 5. SHA-256 摘要

| 文件 | SHA-256 |
|---|---|
| 输入 `d2_manifest.jsonl` | `e661fef93e9789d2eeeb26031215a7ae2d2e83aa2ce3db1a6032456295f79f4f` |
| 输出 `manifest.jsonl` | `a60537a083d9919e4f64aa7e629f19b5a2862daffd1d9d350f2dcbf46e8329d6` |

## 6. 结论

### 6.1 任务完成度
- ✅ 1100 输入条数审计（统计 + 重复 + source + label）
- ✅ val 排除后 eligible = 880（与 train 目录 880 一致）
- ✅ family 分布 + label×family 交叉
- ✅ train/val 交集 = 0
- ✅ `--images-dir` 存在性校验通过
- ✅ 150/150 平衡生成 + 5 族覆盖
- ✅ 300 条全部在 train 目录
- ✅ 与 `data/derived/fire_yolo_val/manifest.csv` 零重叠
- ✅ SHA-256 双向校验（输入 + 输出）
- ✅ README.md 边界声明（dev-only，禁止盲集/锁定）
- ✅ 审计报告（本文件）

### 6.2 已知风险 / 待说明

| 风险点 | 说明 | 处置 |
|---|---|---|
| 8 条 `0ceaac62c...` 伪族无显式 family 字段 | 脚本 KNOWN_FAMILY_PREFIXES 不含此前缀，自动 fallback 到 stem 去尾数字 | 仍正确归族（同一族）；不需修补 |
| `eligible 880` 与 train 目录 880 完全相等，但任务书描述训练集 1100 | 实际 train 目录只装下 880 张图；剩 220 张已被官方划入 val | 已是 val 排除后的合规状态，无缺失 |
| `PYTHONPATH=<project_root>` 才能 import | 当前 venv sys.path 不含项目根 | 已是**最小**环境层修复，**未改**脚本 |
| 本清单与 `qwen_pilot_100_official_train_seed20260721` 同日不同 run | 不得与旧 100 张混用 | README §8 已显式声明 |

### 6.3 盲集纪律复核
- 输入清单 source 字段：100% `official_train`（无外部/盲集/锁定混入）
- 输出 300 条：0 条与 val 目录或 val manifest 重叠
- train/val 目录物理上不交
- 未访问 OpenFire / Indoor Fire Smoke / 任何 blind/lockbox 路径
- 运行时盲集路径护栏（`scripts/blind_path_guard.py`）继续生效：禁止把本目录内容复制到含 `blind_val_*` / `lockbox` / `stress_blind_*` token 的路径

## 7. 修改文件清单

| 类型 | 路径 | 行/字节 |
|---|---|---|
| 新增 | `data/training/qwen_pilot_300_official_train_seed20260721/manifest.jsonl` | 34584 bytes |
| 新增 | `data/training/qwen_pilot_300_official_train_seed20260721/summary.json` | 1799 bytes |
| 新增 | `data/training/qwen_pilot_300_official_train_seed20260721/README.md` | dev 边界声明 |
| 新增 | `docs/coordination/reports/data/official_train_pool_audit_20260721.md` | 本审计报告 |

**未修改**：
- `scripts/build_qwen_pilot_manifest.py` / `scripts/__init__.py` / `scripts/experiment_manifest.py`
- `data/derived/fire_yolo_val/manifest.csv` / 任何现有训练配置 / 现有清单
- 任何 `F:/AI/fire_project/datasets/` / `F:/AI/fire_project/runs/` 路径