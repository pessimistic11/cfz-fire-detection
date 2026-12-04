# F_official 正式评分执行与G1交回

日期：2026-10-16，北京时间。执行方：本机执行agent（本地 GPU RTX 4060 Laptop；无云端、无付费、无平台上传）。依据 [F_official CPU修订独立复审修复与G0正式放行](F_official_CPU修订独立复审修复与G0正式放行_20261016.md)（Codex R，`REVIEW_PASS`，G0=`c433790d…`）。执行根（唯一批准）：`F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt3_Rfix_20261016`。

**结论：R §4 全链一次跑通——score 33/33片 VERIFIED、merge、derive、accept --independent、package --prepare-only、review --stage g1 全部完成。G1草案已写（`a5a6f995…`，`UNSIGNED_DRAFT_BY_EXECUTOR` / `PENDING_REVIEWER`）。执行方未自签G1、未上传、未改源码（源码release仍 `9bc6cbcf…`）。交回R签署G1。**

## 1. 全链执行结果（状态机与证据）

| 步骤 | 终态 | 关键证据 |
|---|---|---|
| score | `ALL_SHARDS_VERIFIED`（33/33片 `VERIFIED`，全部 `reused=False` 新worker） | 总耗时 **1115.7s（约18.6分钟）**；首片（512图）70.2s为有效正式结果，替换原15分钟外推；后段每片约17–21s。`state/state_score_20261016.json` |
| merge | `VERIFIED` | rows=5313、positive=1251；merged CSV `4668d19f033894cf6f02d9c1646a0fead0fda680a0a1f04a3d44a2d435dd2cba`；5313张图片字节重哈希 0 失败；`boundary_watch=[]`；receipt `184f836c…` |
| derive | 派生完成 | positive=1251 / negative=4062；候选JSON `4240f35a…`；receipt `3fcb8399…` |
| accept --independent | `ACCEPTED_EVIDENCE_COMPLETE` | 独立复算 `pass=true`、`label_mismatches=0`、33片身份连续；负例电池（8负例+1正控）通过；acceptance receipt `558be276…`（file `e7395d17…`）；g1_evidence aggregate `d0cef1ff…`（file `7f75f3a4…`） |
| package --prepare-only | `PREPARED_ONLY` | `delivery/prepare_only_20261016/`：F_official_20261016.json + delivery_manifest `28105981…` + SHA256SUMS |
| review --stage g1 | `G1_DRAFT_WRITTEN` | G1草案 `acceptance/G1_signoff_draft_20261016.json`（`a5a6f995…`） |

执行方自检（非替代R复核）：候选JSON为5313成员整数0/1，`positive=1251 / negative=4062 / 其他值=0`；候选文件SHA与derive receipt、delivery manifest完全一致。

## 2. 候选定义与去重

- 阈值 `0.15372359783699113`；定义 `0.5 * YN_3seed_mean + 0.5 * adapted_visual_probability`（复用原5313 `old_visual_score`；比较 `>=` 未舍入）。
- 去重表（G1草案内嵌，对照已提交）：与 C1 / V_external / V_official / V_OR / V_AND **全部不同**；差异位 580 / 632 / 279 / 680 / 231；F_official独有火：V_external 29、V_AND 29，其余0；`identical_to_any_submitted=false`。
- 筛选（工程界，不是成绩）：`conditional_P_upper=1295`、`bound=1.0172820109976433`（公式 `F1 <= 2*P/(P+pos)`）、`do_not_recommend_if_positive_at_least=3042 > 1251` → `do_not_recommend=false`。
- 锚点（复用已批准证据）：a31（receipt `3cee85ab…`，文件 `1df2bfc5…`）与 b17（receipt `63fc884f…`，文件 `d23a0c8b…`）三seed逐seed 0.0差，yn_mean/visual/fused全0差、F标签0差。

## 3. 运行环境判定上下文披露（attempt2/3 拒停的根因、实验与处置）

- 时间线：17:19与17:30两次启动，仅 `environment_live` 一项被拒（其余6项主检查与12项子检查全为True）；被拒指纹 `live_pair=['10.0.26100','10.0.26200']` vs 记录 `['10.0.26200','10.0.26200']`。两份失败回执（`runtime_preflight_20261016_attempt2/attempt3.json`）与探针attempt2/3/4全程保留。
- 根因（已实测复现）：CPython `win32_ver()` 先解析 `ver` 输出。控制台代码页936时 cmd 输出本地化中文（版本字样），版本正则不中 → 回退 `getwindowsversion().platform_version` 兼容串 **10.0.26100**；代码页65001/437时输出英文 `Microsoft Windows [Version 10.0.26200.9711]` → 解析成功 **10.0.26200**（记录口径）。同机同OS（内核26200），两值均在已披露的26100/26200双口径内。
- 梯子实验（运行树外 `F:/AI/fire_project/tmp_cp_experiment_20261016/`，env_probe副本按 run_logged 方式启动）：`pair_sh.json`（`b85e50c5…`）：bash直启 A=26100；`chcp 65001`后 B=26200。`pair_ps.json`（`b8ce1508…`）：bash→PowerShell(chcp前导)→driver，两探针均26200，且探针签名（platform_version=10.0.26200、console_cp=英文、utf8_cp=中文）与R的attempt1探针逐字段相同。
- 处置：链脚本v2（`_revision_selftest_20261016/formal_chain_bom_v2.ps1`，`c9acac9b…`；v1保留）仅增加会话级 `chcp 65001` 前导；transcript（`ed4fcd2a…`）如实记录 `code page before: 936 → after: 65001`。结果：**preflight attempt4 `pass=True failed=[]`（file `515a0c16…`），windows检查走 `live==recorded` 精确相等分支**；probe5（`3f0c3498…`）与R的attempt1同签。
- 披露边界：未改源码、输入、载荷或环境记录（attempt4中 `source_live` 通过，源码release仍 `9bc6cbcf…`；pack/protocol/visual/members/gpu全True）；变化仅为**启动会话的控制台代码页**（启动上下文属性），不是机器环境变化。如R认为须另行处置（如规则放宽或改记双值），执行方按裁决执行。

## 4. 材料勘误（接受R勘误）

- 上一交回报告称attempt2 pytest“8过1跳、CUDA项跳过”——**实际为9 passed**；该版唯一可跳过项为未设battery根时的收据读取测试，未包含CUDA测试。特此更正。
- R指出的证据复审脚本首版像素指纹漏 `shape|dtype|` 前缀（已按冻结口径修订、首版保留；未改模型输入或像素）——一并接受。

## 5. 交回R：G1签署指引

- 草案起点：`acceptance/G1_signoff_draft_20261016.json`（`a5a6f995…`；含5项 reviewer_checklist：重跑独立复算、核对分片/身份链、核对视觉复用桥、核对去重表、按条件界判断是否值得占名额）。
- 签署件落盘：`<执行根>/acceptance/G1_F_official_20261016.json`（或任意路径经 `package --g1 <path>` 传入）。
- 必填字段（`validate_g1_signoff` 逐项校验）：`scope="f_official_score_reuse_20261016_G1_signoff"`；`reviewer.independent=true` 且 `reviewer.id`、`reviewer.signed_at_utc` 非空；`pass=true`；`decisions.F_official.decision="ACCEPT_FOR_SUBMISSION"`；`decisions.F_official.json_sha256="4240f35aa0f2824dea1d0ac8c727d75afc8cd78f397b1624eb96c5fb1eef40c1"`；`decisions.F_official.acceptance_receipt_sha256="558be276fe57e0fe5631af917bf16491364131032c9b1c978688d3f4120369b4"`。
- R签署后执行方动作（未执行、待签）：`package --run-root <根> --g1 <签署件>`（纯CPU）→生成最终交付材料→向用户汇报上传清单；**执行方不上传**。

## 6. 边界与未动项

- 未自签G1、未上传平台、未改源码（`9bc6cbcf…`继续有效）、未开云主机、无付费；N3未动（其实际G1=`13b2c740…`、`allow_automatic_delivery_execution=false`，不自动执行任何N3交付动作）。
- 历史未提交改动未清理/未回滚/未提交；未访问 `.git` 内容；未读取受限目录；未输出凭据。
- 本次全部为本地执行（CPU + 本地GPU RTX 4060），无云端连接。

## 7. 产物速查（根=attempt3_Rfix_20261016；`_revision_selftest_20261016/` 两项实际位于其父目录 `F_official/`，2026-10-16晚按R复核勘误）

| 产物 | SHA256（文件口径） |
|---|---|
| `release/G0_F_official_20261016.json` | `c433790d7f7199bed9364cf0355b4e73b6841ffba15510d633a9338c0baa50f8` |
| `engineering/runtime_preflight_20261016_attempt4.json`（pass=True） | `515a0c16c0ef3673f592c856fb1f9eb466203a9f25b92c45cb23a959e07b4389` |
| `engineering/runtime_env_probe_attempt5_20261016.json` | `3f0c34980a5fb6415b5fc5079ca90ae52d52f4b927aa1100a52a0d9bdb839604` |
| `merged/merged_receipt_20261016.json` | `184f836c35e7f220d52f29259c9a33df530d1f7a874c8a309eba9e9aa2f0478b` |
| `merged/F_official_scores_20261016.csv`（sha256字段） | `4668d19f033894cf6f02d9c1646a0fead0fda680a0a1f04a3d44a2d435dd2cba` |
| `candidates/F_official_20261016.json` | `4240f35aa0f2824dea1d0ac8c727d75afc8cd78f397b1624eb96c5fb1eef40c1` |
| `candidates/derive_receipt_20261016.json` | `3fcb83997cb28c7994b95fb14b1e4982d2362f4e2a83a1f3ed9c74d5f0e2f754` |
| `acceptance/acceptance_F_official_20261016.json` | `e7395d17f971c974b52bad9cfc54a018d9209cbd9f065f385c0bef8f1e8bbdf2`（receipt_sha `558be276…`） |
| `acceptance/independent_recompute_20261016.json` | `2cc87e17f5a9b93ea190e0b58f78b185466019d753e443995b7c25cce5fa326b` |
| `acceptance/negative_battery_20261016/receipt.json` | `a0326962fec4154ba1f68df47c35a64fad02c0a0861f46e1c9bfda3c6f99a6f6` |
| `acceptance/g1_evidence_20261016.json` | `7f75f3a4b853ebd46fdeb22e11d3e6e4392c8f9efe208947e99c352c26b21bb3`（aggregate `d0cef1ff…`） |
| `acceptance/G1_signoff_draft_20261016.json` | `a5a6f995dfb98e6e736e5dad754971d282754fe16653b5e0a092ce3d5c34e145` |
| `delivery/prepare_only_20261016/delivery_manifest_20261016.json` | `28105981117ed59528f831499328fdf70b5471c707c3238b082f7db926fe7faf` |
| `F_official/_revision_selftest_20261016/formal_chain_bom_v2.ps1` | `c9acac9b6d7188132c5deaf9c89149316e34063d1c3ede6034077b6657ded963` |
| `F_official/_revision_selftest_20261016/transcript_chain_v2_20261016.log` | `ed4fcd2acbe89f3f2e0ff05fe191cc3897f8de3e370f0ff612d0abafaa8b1cb9` |
| `F:/AI/fire_project/tmp_cp_experiment_20261016/pair_ps.json` | `b8ce1508409b55063e679be5624f8f2a668183e7a2578d75e641da735b3d0dbb` |
| `F:/AI/fire_project/tmp_cp_experiment_20261016/pair_sh.json` | `b85e50c5886f1d0d67bb0dd6594b712a1c5172d901ca32938bd202a5e0d10c61` |

交付链接检查：2256份文件、469个链接，`errors=[]`、退出码0。文档索引与当前状态已同步。

## 8. 勘误与后续补记（2026-10-16晚）

- 勘误（按R复核§4）：§7表头与两行对 `_revision_selftest_20261016/` 的定位已改正——链脚本v2与transcript实际位于**父目录** `F_official/_revision_selftest_20261016/`；两文件SHA均已由R复核匹配，属路径说明遗漏而非缺证据。
- 后续（由R《F_official G1独立复审与提交交付裁决_20261016》承接，本报告正文不追改其结论）：G1已由R签署（`acceptance/G1_F_official_20261016.json` `e15fc2a7…`）；R已完成最终CPU组包，`delivery/submission_ready_20261016/` 状态 `READY_FOR_USER_UPLOAD`；按R指令**不再执行package、不重跑评分**；用户手动上传 `F_official_20261016.json`（`4240f35a…`，5313张：有火1251 / 无火4062）。
