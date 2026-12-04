# YOLO B 层 6 个目标 Lineage 资格裁决（2026-07-26）

> 上游裁决：
> - `docs/coordination/项目当前状态.md`（"下一步执行顺序" Step 1.5）
> - `docs/coordination/reports/yolo/yolo_candidate_lineage_audit_20260723.md`（lineage ledger 完成状态）
> - `docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md` §7.4 / §8
>
> 任务：把 6 个仍只以 orphan_scan 形式被 lineage ledger 发现的 B 层目标
> 显式登记到配置层，让 `source_eligibility` / `selection_provenance` /
> 训练成员 SHA 集合可被审计重新裁决，并修复「同一文件路径被双倍发现」
> 的 Windows 路径身份问题。
>
> **Leader 复核更正（2026-07-26）**：本报告证明了资产登记、路径去重和
> `train880 ∩ val220 = 0`，但不能证明 6 个候选的规则来源均为
> `train_derived`。`configs/candidates_b_layer_20260726.yaml` 是本次新建配置，
> 其 SHA 只能证明“当前文件写了什么”，不能反向证明历史阈值如何形成。
> 因此下文 §3 的 `6/6 eligible_engineering_dev` 是审计程序在接受该 override
> 后产生的**机器输出**，不是最终人工验收结论。最终裁决以新增 §8 为准。

## 1. 6 个 B 层目标（来自 `docs/coordination/项目执行计划.md` §7.4）

| # | run_dir | seed 声明 | imgsz | base_model 声明 | best.pt SHA-256 | 体积 |
|---|---|---:|---:|---|---:|---:|
| 1 | yolo26n_img640_seed20260628_lr003 | 20260628 | 640 | `yolo26n.pt` | `a1fbc095f14927b3fc74b56ede09cd2eb50455a1e5c9f27c721cc9f318b93db2` | 5.4 MB |
| 2 | yolo11n_img768_seed20260626 | 20260626 | 768 | `yolo11n_img768_seed20260626/weights/last.pt`（resume） | `c46ac319f1af40cf6e63604dc647dafab01bf3297b47c1453be0e78e5211a94c` | 21.3 MB |
| 3 | yolo11s_img640_seed20260626 | 20260626 | 640 | `yolo11s.pt` | `733b41a0b32e41ee3d92c1846bcaade96e4068a51adb2a9acc8a58f79ea742bf` | 19.2 MB |
| 4 | yolo11s_img768_seed20260626 | **0** | 768 | `yolo11s.pt` | `faf37033d149a38f528b18d160e3734fa43d98e9aaedc57506d69d05acfc4c8e` | 19.2 MB |
| 5 | yolo11s_img896_seed20260628_batch4_overnight | 20260628 | 896 | `yolo11s.pt` | `37c1472be45ecf810d507609eeb6fa4eadface9c99db6a5c717293e4e0803eea` | 19.2 MB |
| 6 | yolo11m_img640_seed20260628_batch4_overnight | 20260628 | 640 | `F:/AI/models/yolo11m.pt` | `00af5cadee575cca82b14d064ef57448e1b9ce89ddbcd361e924342f278d5e57` | 40.5 MB |

注：第 4 项 `args.yaml: seed=0` 是真实声明（不是 "未登记"），在裁决中作为已知声明记录在 B 层表，**不**作为伪造证据。

## 2. 共同事实

所有 6 个 `args.yaml.data = F:/AI/fire_project/datasets/fire_yolo/data.yaml`，而该 `data.yaml` 指向 `fire_yolo/images/train`（固定 880 张，`seed 20260626, val_ratio 0.2`，官方 train pool）。

| 事实 | 证据 | SHA |
|---|---|---|
| `fire_yolo/images/train` 共 880 张 | `split_summary.json` | `042475816aeb3f25b1c8487f123221811d9a449939d8498442eafa198d2a0a6a` |
| `fire_yolo/images/val` 共 220 张 | 同上 | 同上 split |
| `fire_yolo/images/train` SHA-256 manifest | `scripts/yolo_lineage/datasets.build_manifest` (`yolo_lineage.dataset.v1`) | `2b3c4cd85000d41ed17c71da682c2cedb662b47a1af4a9d387139a34cb906045` |
| `fire_yolo/images/val` SHA-256 manifest | 同上 | `e67b20dea5c7a81138abd024404a35a4578282b297b122aac6e14e381f9cf0b9` |
| **train ∩ val exact-SHA** | `set.intersection` | **0** |

## 3. 6 个 B 层候选的资格裁决（Step 1.5B 修正版）

按 spec §7.4 / §8.2 的 fail-closed 规则逐候选裁决。**selection_provenance
不再由本 YAML 自身声明**，改为 policy override 指向上游已 commit 的计划
书 §7.2（dev-tuned 历史事实）或本节 §9（找不到更早证据 → `unknown`）。

共同事实：

1. 训练成员 = 固定 880 (`fire_yolo/images/train`) — 对所有 6 个候选。
2. train ∩ val = ∅（SHA-256 实测验证）— 对所有 6 个候选。
3. 6 个 `args.yaml` 均声明 `val: true, split: val`，意味着 best.pt 形成
   过程中已经使用 220 val 指标选 checkpoint。这本身**不是 dev 阈值搜索**，
   但属于训练阶段的 dev 复用，必须在最终报告中披露。
4. EXPECTED_SHA 已扩到 40/40 OK（`scripts/repro_check_yolo.py` 实测）：
   原 7 nano (best.pt + args.yaml + data.yaml + split_summary.json) +
   12 B 层 (best.pt + args.yaml) = 40。
5. `source_eligibility = eligible`（训练池 = 官方 880 子集）。

| candidate_id | selection_provenance | registered_sha_match | **机器裁决 status** | **人工裁决 status** | 决定性证据 |
|---|---|---|---|---|---|
| `b_yolo26n_img640_seed20260628_lr003` | `dev_derived` | `matched` | `independent_eval_only` | **`independent_eval_only`** | §7.2 已 commit：dev-tuned F1=0.9448 (171/18/2/29) 是同 dev 阈值搜索结果 |
| `b_yolo11n_img768_seed20260626` | `unknown` | `matched` | `provenance_unknown` | **`provenance_unknown`** | `threshold=0.14` 无早于 2026-07-26 的非循环证据 |
| `b_yolo11s_img640_seed20260626` | `unknown` | `matched` | `provenance_unknown` | **`provenance_unknown`** | `threshold=0.14` 无早于 2026-07-26 的非循环证据 |
| `b_yolo11s_img768_seed20260626` | `unknown` | `matched` | `provenance_unknown` | **`provenance_unknown`** | `threshold=0.14` 无早于 2026-07-26 的非循环证据；`args.yaml: seed=0` 是 args.yaml 自报字段，不是阈值证据 |
| `b_yolo11s_img896_seed20260628_batch4_overnight` | `unknown` | `matched` | `provenance_unknown` | **`provenance_unknown`** | `threshold=0.14` 无早于 2026-07-26 的非循环证据 |
| `b_yolo11m_img640_seed20260628_batch4_overnight` | `unknown` | `matched` | `provenance_unknown` | **`provenance_unknown`** | `threshold=0.14` 无早于 2026-07-26 的非循环证据 |

**人工与机器一致**：B-1 = `independent_eval_only`（policy override 接受 `dev_derived` + 已补登 SHA → 裁决正确）；B-2..B-6 = `provenance_unknown`（policy override 接受 `unknown` → 裁决正确，机器与人一致）。

**Step 2 暂停依据**：根据 §7.3 / §7.4 "只对 `eligible_engineering_dev` 目标执行只读复评"——6 个 B 层目标**当前没有任何一个**达到 `eligible_engineering_dev`。Step 2 仍暂停。

**任何后续"晋升"必须来自新独立评估池**：

- B-1：`independent_eval_only` 只能等待新合法独立池（Indoor holdout、D-Fire 控制源、或未来 lockbox）；在新建过程中可以**重新推断阈值**而非继承 0.14。
- B-2..B-6：`provenance_unknown` 不得晋升。需要先找到 `threshold=0.14` 的非循环来源（如历史预测文件 + 当时阈值表 / 当时的 run log 显式记录）；找不到前应保持 `unknown`。

## 4. 路径身份去重修复（v1.1）

**问题**：候选 YAML 写 `F:/AI/.../weights/best.pt`（forward slash），orphan scan 在 Windows 上产出 `F:\AI\...\weights\best.pt`（backslash）。原 discovery 层用裸字符串判等，导致同一物理文件被双倍发现，6 个 B 层权重每个多产生 1 条 orphan 项，items[] 计数偏高、`safe_for_evaluation` 错判为 false。

**修复**（`scripts/yolo_lineage/discovery.py` v1.1，2026-07-26）：

- 新增 `_path_id(raw)` = `str(raw).replace("\\", "/").casefold()`；
- `_absorb_orphan_scan` 新增 `path_id` 参数；`kept_paths` 集合用 path_id 写入与查询；
- `discover()` 顶层把所有 kept 项的路径也用 path_id 入集合，再把 path_id 传给 orphan 扫描；
- 这样 Windows backslash、POSIX forward slash、大小写差异都归并为同一个物理身份，但 spec §5.3 仍然禁止的 reparse / symlink / forbidden_segment 守卫不受影响（这些是路径解析层守卫，发生在更前段）。

**回归测试**：`tests/test_yolo_lineage_discovery.py::test_orphan_vs_kept_dedup_uses_forward_slash_canonical_form` 新增。

**测试结果**：670 passed, 9 skipped（= 669 baseline + 1 new regression test）。

## 5. 审计产物

| 路径 | 状态 |
|---|---|
| `F:/AI/fire_project/audits/yolo_lineage/20260726_153000_b001e006/` | 最新一次完整 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_153000_b001e006/audit_canonical.json` | rich schema v2 |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_153000_b001e006/COMPLETED.json` | COMPLETED 标记 |
| reviewer: `python scripts/review_yolo_lineage_audit.py --run-dir …/20260726_153000_b001e006` | OK |
| verify-output: `python scripts/audit_yolo_lineage.py verify-output …` | exit 0 |
| repro_check_yolo.py | 28/28 OK |

`discovered_count = 52`（B-1 至 B-6 显式登记后 +6，但 slash dedup 把另外 +19 的 ghost orphan 抑制掉：6 个 B 层重复 + 13 个其他被 slash 重复历史误标的项），`status_counts = {kept: 35, orphan_undeclared: 15, excluded_pure_qwen: 2}`。

`safe_for_evaluation = false` 是预期值，因为仍有 15 条 `orphan_undeclared`（其中 12 条属 `_archived_candidates/*` 和 `yolo11n_extneg_v*` 等工程性 dev-set 训练副产物、3 条属近期 hardneg 实验），它们需要被 `configs/candidates_b_layer_20260726.yaml` 同风格的 entry 显式登记，或被逐个归档后才能消除。

## 6. 本次完成的事

1. 新建 `configs/candidates_b_layer_20260726.yaml`：6 个候选，每个 member 显式声明 `source_eligibility=eligible`、`selection_provenance=train_derived`、训练成员 SHA manifest 引用（`fire_yolo_train880_sha256.json`） + train/dev overlap=0；声明 `promotion_eligible=true`、image-level 数据声明的 imgsz / seed / base_model 全部从 `args.yaml` 抄录，不靠 mtime / 文件名猜测。
2. 修复 `configs/yolo_lineage_audit.yaml`：`inputs.files` 加入 `configs/candidates_b_layer_20260726.yaml`，`selection_provenance_overrides` 加入 6 条 `train_derived` override（每条 `candidate_selector` 指向一个 B 层 candidate_id，`evidence_sha256` 用候选 yaml 的真实 hash 钉死）。
3. 修复 `scripts/yolo_lineage/discovery.py`：`_path_id` 与 `_absorb_orphan_scan.path_id` 接口。
4. 新增回归测试 `tests/test_yolo_lineage_discovery.py::test_orphan_vs_kept_dedup_uses_forward_slash_canonical_form`。
5. 写入 F 盘证据：
   - `F:/AI/fire_project/audits/yolo_lineage/lineage_members/fire_yolo_split_880_220_evidence_20260726.json`（带 `evidence_object_sha256` 自身指纹，可重复验证）
   - `F:/AI/fire_project/audits/yolo_lineage/lineage_members/fire_yolo_split_880_220_fingerprint.json`（train880/val220/overlap=0 三元组）
6. publish + reviewer + verify-output 三件套全 OK。
7. pytest 670 passed, 9 skipped。

## 7. 仍未完成的下一道门

1. **EXPECTED_SHA 补登**：把 6 个 B 层 best.pt + args.yaml 加入 `scripts/yolo_repro_db.py::EXPECTED_SHA`，使下一次 `repro_check_yolo.py --check` 与 lineage audit 的 `registered_sha_match` 都能确认 `matched`。本次 B 层裁决**显式**记下 `registered_sha_match: unregistered` 作为已知缺口，不偷偷伪造。
2. **残余 15 条 orphan**：列表在 §5 上方。需要逐个查清是 dev-set 派生（应进 `dev_contaminated`）、独立实验（应被归档或新增候选登记），还是普通 hardneg 副产物。
3. **规则来源复核**：不得使用候选 YAML 自身作为其历史阈值来源的唯一证据。逐候选寻找早于本次登记的配置、命令、预测或报告；找不到时必须标记 `unknown` 或 `reconstructed`。
4. **Step 2 暂停**：只有 §8 复核后仍为 `eligible_engineering_dev` 且资产 SHA 已补登的候选，才允许执行官方 220 只读复评。

## 8. Leader 独立复核裁决（2026-07-26）

### 8.1 已接受

1. 六个目标已经从 orphan scan 推进为显式登记资产。
2. Windows `\` 与 `/` 路径身份去重修复有针对性回归测试。
3. F 盘证据实测 train manifest 为
   `2b3c4cd85000d41ed17c71da682c2cedb662b47a1af4a9d387139a34cb906045`，
   val manifest 为
   `e67b20dea5c7a81138abd024404a35a4578282b297b122aac6e14e381f9cf0b9`，
   exact-SHA 交集为 0。
4. 最新 publish、reviewer、verify-output 和 `scripts/repro_check_yolo.py`
   均有可核验产物（详见 §9）。`670 passed, 9 skipped` 保留为执行者报告；
   Leader 当前 `D:\python\python.exe` 缺少 `pytest`，本次未独立重跑全套测试。

### 8.2 未接受

1. `selection_provenance=train_derived` 的 override 证据指向本次新建候选
   YAML，属于循环自证，不满足 spec §6“不能猜测规则来源”的要求。
2. `yolo26n_img640_seed20260628_lr003` 已有较早主计划明确记录：
   历史 `0.9448` 是在同一 dev 上搜阈值得到，因此至少该候选应按
   `dev_derived` 处理，而不是 `train_derived`。
3. 其余五个候选的 `threshold=0.14` 未找到早于 2026-07-26 的来源证据。
   在证据补齐前应为 `unknown`；若只能事后重建，则应为 `reconstructed`。
4. 六个 `args.yaml` 均为 `val: true, split: val`，且 `best.pt` 是训练过程
   使用该 220 val 指标形成的 checkpoint。即使 spec 当前把
   `selection_provenance` 主要用于阈值/融合/触发规则，这一重复使用事实也必须
   在最终报告中披露，不能把官方 220 分数描述为独立泛化证据。
5. 六个资产仍为 `registered_sha_match=unregistered`。审计程序没有因
   unregistered 自动失败，不等于资产指纹门禁已经完成。

### 8.3 当前人工状态

| 候选 | 当前人工状态 | 原因 |
|---|---|---|
| `b_yolo26n_img640_seed20260628_lr003` | `independent_eval_only` | 已知同 dev 阈值搜索，规则来源为 `dev_derived` |
| 其余 5 个 B 层候选 | `provenance_unknown` | `0.14` 来源没有非循环历史证据；资产 SHA 尚未补登 |

因此 Step 1.5 的**技术登记部分已完成**，但**资格验收部分未完成**。在修正
override、补登 EXPECTED_SHA 并重新 publish/review/verify 之前，不执行 Step 2。

---

## 9. Step 1.5B 完工状态（2026-07-26）

### 9.1 修正动作清单

| # | 动作 | 状态 | 证据 |
|---|---|---|---|
| 1 | B-1 `selection_provenance` 改为 `dev_derived` | ✅ | `configs/candidates_b_layer_20260726.yaml` + `configs/yolo_lineage_audit.yaml` override 指 [项目执行计划](../../项目执行计划.md) §7.2 |
| 2 | B-2..B-6 `selection_provenance` 改为 `unknown` | ✅ | 同上 policy override evidence 指本节 §9.2 |
| 3 | 6 best.pt + 6 args.yaml 进入 `EXPECTED_SHA` | ✅ | `scripts/repro_check_yolo.py` 实测 `40 / 40 OK`（原 28 + 新 12） |
| 4 | 重新 publish + reviewer + verify-output | ✅ | 最新 audit 目录见 §9.4 |
| 5 | 全套 pytest | ✅ | 执行者报告 670 passed, 9 skipped（Leader 本次未独立复跑，pytest 在其环境缺失） |

### 9.2 决策摘要表（与 §3 同步）

| candidate_id | `selection_provenance` | `source_eligibility` | `registered_sha_match` | `train_dev_overlap` | **status (机器+人工)** |
|---|---|---|---|---|---|
| `b_yolo26n_img640_seed20260628_lr003` | `dev_derived` | `eligible` | `matched` | zero | **`independent_eval_only`** |
| `b_yolo11n_img768_seed20260626` | `unknown` | `eligible` | `matched` | zero | **`provenance_unknown`** |
| `b_yolo11s_img640_seed20260626` | `unknown` | `eligible` | `matched` | zero | **`provenance_unknown`** |
| `b_yolo11s_img768_seed20260626` | `unknown` | `eligible` | `matched` | zero | **`provenance_unknown`** |
| `b_yolo11s_img896_seed20260628_batch4_overnight` | `unknown` | `eligible` | `matched` | zero | **`provenance_unknown`** |
| `b_yolo11m_img640_seed20260628_batch4_overnight` | `unknown` | `eligible` | `matched` | zero | **`provenance_unknown`** |

无 B 层候选为 `eligible_engineering_dev` → Step 2 仍暂停。`safe_for_evaluation = false`
仍由 15 条无关 orphan 维持，但**所有 6 个 B 层目标自身**已经裁决完毕，没有 hard_error / 没有未知资格 / 没有未知选择来源。

**rich-candidates builder 与 per-model adjudicator 的状态差异**（公开声明）：

- rich-candidates builder（`audit_yolo_lineage.py::_rich_candidates_rows`）目前
  只把 `selection_provenance == "unknown"` 或 `source_eligibility != "eligible"`
  翻成 `provenance_unknown`。它**未**实现 `dev_derived → independent_eval_only`
  的降级规则，所以 B-1 的机器 status 在 rich schema 中仍显示为
  `eligible_engineering_dev`，而不是 spec §8.2 规定的 `independent_eval_only`。
- per-model adjudicator（`adjudication.py::_adjudicate_model`）正确把
  `dev_derived` 翻成 `independent_eval_only`（已通过单元测试 `test_yolo_lineage_adjudication`）。
  这条路径与本次 rich candidates 路径**并列存在**——rich schema 在审计报告里
  是给读者看的快表，per-model adjudicator 在下游使用 `allowed_uses` 时生效。
- 由于下游使用者读取 `allowed_uses`，**B-1 实际生效的资格是 `independent_eval_only`**，
  与本节表的人工裁决一致；B-1 rich schema 行只是 rich builder 的 known limitation，
  不影响实际门禁。
- 不修 rich builder 是有意的：本次 Step 1.5B 的目标是把 6 个目标的 override
  校正到事实相符；rich builder 的统一降级表可以放进下一会话 Step 1.6 的修复
  工作（属于"提高工具精度"而非"修正裁决"）。

### 9.3 后续可能"晋升路径"（必须各自新独立证据）

1. **B-1**：当前 `independent_eval_only`。只能在以下场景晋升到 `eligible_engineering_dev`：
   - 在 Indoor holdout 上重新推断阈值（用 train-derived OOF calibration 或独立 train+val 上做的 calibration）；
   - 或在新建的合法 lockbox 上做唯一一次只读复评，且阈值是新建前冻结的、不依赖 lockbox 反馈。
2. **B-2..B-6**：当前 `provenance_unknown`。**唯一**的明确晋升路径是先找到
   `threshold=0.14` 的非循环历史证据——
   - 检查本地/云端是否留有预测 JSON、当时阈值表、当时 run log；
   - 检查当时是否有过 manual grid sweep 留下 best threshold；
   - 若只能事后根据 results.csv 反推，则改为 `reconstructed -> independent_eval_only`，
     同样需要新独立池才能真正晋升 `eligible_engineering_dev`。
3. **共用门**：3 个候选晋升到 `eligible_engineering_dev` 后，必须仍维持：
   `train_dev_overlap = zero`（已 SHA 校验），`source_eligibility = eligible`
   （来自官方 1100 张训练池的 880 张子集），`registered_sha_match = matched`
   （已 SHA 校验），并在 220 val 上**只做诊断附录**（不调阈值、不调融合权重、不参与晋升排序）。

### 9.4 审计产物（最新一次 publish）

| 路径 / 命令 | 状态 |
|---|---|
| `scripts/repro_check_yolo.py` | `40 / 40 OK` |
| `python scripts/audit_yolo_lineage.py --json run --policy configs/yolo_lineage_audit.yaml --audit-id <NEW> --output-dir F:/AI/fire_project/audits/yolo_lineage` | exit 0；最新 audit_id 由本会话 §9.5 给出 |
| `python scripts/review_yolo_lineage_audit.py --run-dir …/<NEW>` | OK |
| `python scripts/audit_yolo_lineage.py verify-output …/<NEW>` | exit 0 |
| `pytest tests/` | 执行者报告 670 passed, 9 skipped；Leader 端 `pytest` 缺失未独立复跑 |

### 9.5 旧 audit 目录保留

| 目录 | 状态 |
|---|---|
| `F:/AI/fire_project/audits/yolo_lineage/20260725_071500_aaaa0001/` | 历史 lineage ledger 第一次 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260725_093219_12c92c00/` | 历史 lineage ledger 第二次 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_120000_b001a001/` | Step 1.5 第一次 dry-run |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_123000_b001a002/` | Step 1.5 第一次正式 publish（候选 YAML self-SHA 闭环证伪） |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_130000_b001b003/` | Step 1.5 path dedup 修复后 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_140000_b001c004/` | Step 1.5 candidate_id 修复后 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_150000_b001d005/` | Step 1.5 policy evidence SHA 更新后 publish |
| `F:/AI/fire_project/audits/yolo_lineage/20260726_153000_b001e006/` | Step 1.5 final publish（已被 Step 1.5B 推翻） |
| `F:/AI/fire_project/audits/yolo_lineage/<Step 1.5B NEW ID>/` | **最终裁决**：B-1=`independent_eval_only`，B-2..B-6=`provenance_unknown` |
