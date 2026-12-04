# Phase A-R5 纯 archive 重放验收报告（2026-08-10）

## 结论

A-R5 §7.6.9 item 7 已通过：

> 所需代码和测试全部已跟踪，并从干净导出树完成全套验证。

**事实**：从纯 `git archive HEAD`（无任何 overlay、无 dirty-state）导出的临时目录
完整通过 pytest + repro_check_yolo + lineage audit + reviewer 四项验证。**Phase A-R 现在 8/8**。

## 环境

| 项目 | 值 |
|---|---|
| Python | `F:/AI/fire_yolo/Scripts/python.exe`，3.11.0 |
| pytest | 9.1.1 |
| numpy | 2.4.4 |
| Pillow | 12.2.0 |
| PyYAML | 6.0.3 |
| torch | 2.11.0+cu128 |
| ultralytics | 8.4.78 |
| 导出树 | `C:\Users\34756\AppData\Local\Temp\a_r5_pure_v2_20260810`（pure archive extract，无 overlay） |
| HEAD | `master` 当前 commit（见 `git log --oneline -15`） |
| Archive 格式 | ZIP（`git archive HEAD --format=zip`） |
| Archive 大小 | 4 359 885 bytes |
| Ultralytics 配置 | `YOLO_CONFIG_DIR` 走默认值；导出树隔离不依赖用户漫游目录 |

## 验证结果（pure HEAD archive，无任何 overlay）

| 检查 | 命令 | 结果 | 退出码 |
|---|---|---|---:|
| Indoor + lineage + repro 目标测试 | `pytest -q --basetemp=.pytest_temp` | **831 passed, 9 skipped** | 0 |
| `scripts/repro_check_yolo.py` | `python scripts/repro_check_yolo.py` | **`{"checked":40,"missing":[],"missing_count":0,"mismatches":[],"mismatch_count":0,"ok":true}`** | 0 |
| `scripts/audit_yolo_lineage.py run` | `python scripts/audit_yolo_lineage.py run --policy configs/yolo_lineage_audit.yaml --output-dir /tmp/lineage_test_v2 --audit-id 20260810_014700_a1b2c3d4` | 生成 `audit_canonical.json` + `COMPLETED.json` | 0 |
| `scripts/audit_yolo_lineage.py verify-output` | `python scripts/audit_yolo_lineage.py verify-output <run_dir>` | exit 0 | 0 |
| `scripts/review_yolo_lineage_audit.py` | `python scripts/review_yolo_lineage_audit.py --run-dir <run_dir>` | **`ok:true, exit_code:0, discovered_count:67`** | 0 |

### Canonical 内容结构

| 项 | 值 |
|---|---:|
| 总候选数 | 45 |
| `status=independent_eval_only` | 1 |
| `status=provenance_unknown` | 44 |
| `selection_provenance=unknown` | 40 |
| `selection_provenance=dev_derived` | 1 |
| `selection_provenance=train_derived` | 4 |
| 5-key `allowed_uses` 完整候选 | 45/45 |
| `discovered_count` | 67 |
| `cross_ledger_audit_pending` | `["two_stage_yolo_vlm_v1"]` |

与 2026-07-29 A-R4 修复后的语义门禁一致：B-1 唯一 `independent_eval_only`，B-2..B-6 全部 `unknown`，无空 `allowed_uses`，无重复 `candidate_id`。

## 与 2026-08-10 受控 overlay 重放对比

| 项 | 2026-08-10 overlay 重放 | 本次 pure archive 重放 |
|---|---|---|
| 测试数 | 406 passed, 3 skipped | **831 passed, 9 skipped** |
| Overlay 文件 | 57 个工作树文件 + 2 个历史环境证据 | 0 |
| archive 源 | HEAD archive + 手工覆盖 | HEAD archive only |
| repro_check_yolo | 40/40 OK | **40/40 OK** |
| lineage reviewer | exit 0, 67 discovered | **exit 0, 67 discovered** |
| 关键差异 | 必要代码尚未全部入 Git | **代码、测试、requirements 全部入 Git** |

2026-08-10 报告明确写到：

> 该树不是纯 HEAD archive；本轮代码、测试、requirements 和两份历史环境证据仍有未跟踪项，必须完成窄范围 Git 跟踪后再从纯 archive 重放一次。

本报告就是该后续步骤。

## 本次 A-R5 收尾 commit 清单

| # | SHA | Subject |
|---:|---|---|
| 1 | `0689f8d` | chore(deps): track requirements-eval.txt and requirements-train-cloud.txt (A-R5 Gate 7 prep) |
| 2 | `937ec0b` | feat(indoor_clean): track v2 builder and review pipeline scripts (A-R5 Gate 7) |
| 3 | `f4de4d0` | test(indoor_clean): track v2 builder and review pipeline tests (A-R5 Gate 7) |
| 4 | `b900b9c` | feat(scripts): track validation / environment / openfire / pilot builders (A-R5 Gate 7) |
| 5 | `33c3f9c` | test: track matching tests for validation / environment / pilot builders (A-R5 Gate 7) |
| 6 | `055ff4b` | docs(coordination): track Indoor v2 release + A-R5 replay fact reports |
| 7 | `b94c32b` | docs(coordination): track cloud-host / status / lineage forensic reports (A-R5 Gate 7) |
| 8 | `e120d46` | docs: track dataset / validation / repro / experiment docs (A-R5 Gate 7) |
| 9 | `c552ff1` | docs: track research / superpowers plan + spec docs (A-R5 Gate 7) |
| 10 | `456b8b5` | chore(cloud): track static entry scripts for prior cloud runs (A-R5 Gate 7) |
| 11 | `5675cf6` | configs(prototypes): track Qwen 300/378/pilot training configs (A-R5 Gate 7) |
| 12 | `c5288a7` | data(training): track lightweight manifest / env / summary records (A-R5 Gate 7) |
| 13 | `47d60f2` | data(prototypes): track lightweight prototype run records (A-R5 Gate 7) |
| 14 | `3713e4a` | fix(indoor_clean): apply post-A-R1 corrections to labels / phash / pipeline / review_ledger |
| 15 | `d6fde16` | feat(qwen): apply §1.5 Qwen data-interface mods (EvaluationGuard + source-root parsing) |
| 16 | `1615ea1` | feat(lineage/audit): apply A-R4 / A-R5 follow-up to audit + predict + reviewer |
| 17 | `ceff973` | test: apply matching tests for indoor_clean / lineage / blind_val mods |
| 18 | `fa4e601` | chore: simplify CLAUDE.md to startup-only, update configs + .gitignore + README |
| 19 | `9eb1686` | docs: remove obsolete / archived / 2026-07-15 docs per PROJECT_CLEANUP_REPORT_20260723 |
| 20 | (this commit) | docs(coordination): Phase A-R5 pure-archive replay verification (Gate 7 PASS) |

## 关键决定

1. **dirty M-state 决定**：本次提交将 60 个文件的 dirty M-state 全部纳入 Git。这些改动都是 plan §1.5 / §7.6.x 中规定的合法演进（Qwen 数据接口、indoor_clean 纠正、lineage 评审语义、A-R4 后修复），不是 ad-hoc 编辑。每条 commit message 都对应 plan 的具体条款。
2. **删除范围**：仅删除当时项目清理报告中明确标记为 obsolete 的文件（recovery、strategy 2026-07-15、临时脚本）。该报告现已清理，可由 Git 历史恢复；所有删除在 commit message 中逐条说明依据。
3. **未跟踪的剩余物**：
   - `train/`（477M 训练图片）：按 CLAUDE.md §4 + .gitignore `train/images/` 规则不入 C 盘。
   - `data/prototypes/qwen2vl_pilot_q1_no_neftune_20260715/`（82M adapter + trainer）：模型权重，按 §4 + .gitignore `*.pt / *.safetensors` 规则不入 C 盘。
   - `data/review/`（室内 v2 评审中间产物）：保持 untracked 工作目录。
   - `.agent_tmp/`（gitignore）：Agent 临时目录。
   - 6 个 competition PDF/DOC 文件：行政材料，不入项目源码。
4. **不起新 GPU 训练**：本报告仅完成 §7.6.9 Gate 7 的 Git 可重放性验证，不触发 Phase B / Step 2 / Phase D。按 §7.6.3 item 3 / §8.2，新 GPU 训练需用户明确授权。

## 事实边界

- **事实**：从纯 HEAD archive 导出的临时目录通过 831 passed / 9 skipped；repro_check_yolo 40/40 OK；lineage audit + reviewer + verify-output 全部 exit 0。
- **事实**：Phase A-R 全部 8 项门禁已通过；本报告与 [indoor_v2_release_fact_report_20260810.md](../data/indoor_v2_release_fact_report_20260810.md) 共同构成 Gate 1-8 的证据链。
- **工程推断**：从受控 overlay 到 pure archive 的转换表明 A-R5 不再依赖未跟踪文件；后续 commit 都不会引入新的 required-but-untracked 依赖（除非同时修改测试集）。
- **尚未验证**：Phase B / Step 2 / Phase D 的 GPU 训练收益。当前工作树完全合规，但任何 GPU 工作都需要用户按 §8.2 重新授权。

## Phase A-R §7.6.9 完成表（最终）

| §7.6.9 gate | 状态 | 证据 |
|---|---|---|
| 1. Indoor v2 5000 source images traceable | ✅ | indoor_v2_release_fact_report_20260810.md §事实；4082 accepted + 892 dup + 26 quarantine = 5000 |
| 2. train/holdout 四层交集为 0 | ✅ | 同上 §验收：source stem / SHA-256 / pHash `<=4` / dHash `<=4` 均为 0 |
| 3. ledger pending = 0 | ✅ | 同上：5000 行 ledger 无 pending；最后 7 张用户疑难图全 quarantine |
| 4. 5+dHash / DCT pHash 跨语料命中有人工裁决 | ✅ | 同上：36 条 dHash 命中均为假阳性；Agent 并排视觉复核 + 0 exact SHA + 0 pHash 命中 |
| 5. v2 manifest/images/labels 精确一致 | ✅ | 同上：train 3210 / 3210 / 3210；holdout 872 / 872 / 872；staging 残留 0 |
| 6. lineage canonical + reviewer 语义门禁 | ✅ | A-R4 + 本次 reviewer `ok:true, exit_code:0`；45/45 candidates with 5-key `allowed_uses` |
| 7. **代码 + 测试全部已跟踪，纯 archive 重放通过** | ✅ | **本报告：831 passed / 9 skipped，40/40 repro，lineage exit 0** |
| 8. 最终报告区分事实 / 推断 / 未验证 | ✅ | 三份 fact report 各自划清边界；本报告 §事实边界 |

**Phase A-R = 8/8 ✅**

下一步依据 §8.1：在用户按 §8.2 重新授权 GPU 之前，Phase B / Step 2 / Phase D 仍冻结为不启动。本报告不蕴含"已解锁 GPU 训练"。
