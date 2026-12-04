# F_official CPU修复修订交回R复审

日期：2026-10-16，北京时间。执行方：ZCode执行agent。性质：对[G0独立复审与CPU修复要求](F_official_G0独立复审与CPU修复要求_20261016.md)（裁决`REVIEW_NEEDS_CPU_FIXES`）的一次性CPU修订交回。**本修订未启动正式评分、未GPU前向、未训练/云端/付费/上传，未改模型、batch、视觉源、融合与阈值。** 等待R重审并（若通过）签署实际`release/G0_F_official_20261016.json`；签署前不执行33片正式评分。

新执行目录：`F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt2_20261016/`。旧目录`attempt1_20261016/`（旧草案`29cba9a2…`、旧源码release`e4ac25d3…`、旧comparison`14696761…`、全部失败/被取代现场）完整保留、未动。

## 1. 新修订身份与新旧源码/证据桥

- 新源码release：**`ed4216c74ad2e2d0937661b7c28dd846c78cf43151304f884e6c1c8939142182`**（23个模块文件；旧20个）。
- 完整diff+新源码身份+锚点名单：`inputs/source_diff_bridge_20261016.json`（`8ba4fb70467ef5aaee401433ff47bc8948f7ccf25d395af24a03a8743ff4738d`）——**changed 9**（`__init__/accept_stage/anchor_stage/battery/common/review_materials/score_stage/tests/test_units/verify_stage`）、**added 3**（`preflight.py/sourcediff.py/r_probe_replay.py`）、**removed 0**；每文件统一diff全文在内；该桥还把两处勘误与本轮正确序列机器嵌入了`errata`段。
- **数值路径字节恒等（复用48图GPU证据的前提）**：`pack_runner.py / pack_io.py / anchors.py / visual_bridge.py / env_probe.py` 五件与旧封存快照**逐字节相同**（bridge 内 `byte_identical=true` 全列）；三份YN权重SHA与锚点名单A31/B17均未变（bridge 内 `anchor_lists.names_equal=true`）。
- 输入绑定：新草案 `release/G0_draft_unsigned_20261016.json` = **`b59992200cc66d7dd9a0a1db1ef3e74b2fe9a18759b2a4ec33aefb1fb82f40c6`**（17件证据清单）。
- 旧GPU证据复用桥：`engineering/anchor_comparison_20261016.json`（文件**`24a3c8b8…`**，对象`3986f75c…`，`mode=reuse_prior_anchor_evidence`）绑定R已独立核验的四件旧证据文件SHA：comparison `14696761…`、a31收据`3cee85ab…`（对象`1df2bfc5…`）、b17收据`63fc884f…`（对象`d23a0c8b…`）、gpu_preflight `0ec7e084…`；旧收据以**字节拷贝**进入新根（拷贝=源SHA），锚点阶段**无任何GPU前向**。48张图数值证据（01–31/17名单、逐seed/均值/视觉/融合全0差、0标签差）在`verify --stage engineering`下从旧原始CSV**重新复算通过**（10/10，含新`reuse_bridge`检查；收据`c8ca742e…`）。

## 2. 四项阻断修复与证据

### A. 对象SHA/文件SHA区分与真实签署结构（已修）

- 草案`anchor`块现携带双字段：`comparison_file_sha256`（=比较JSON**文件**SHA，`24a3c8b8…`）与`comparison_object_sha256`（文档内规范对象SHA，`3986f75c…`），并带`sha_field_guide`明确：**签署件`anchor.comparison_sha256`必须绑文件SHA**（即`score_stage.validate_g0`实际比较值），对象SHA以`anchor.comparison_object_sha256`保留、存在时验证器复核。
- 转换以唯一函数`review_materials.signoff_anchor_from_draft`实现。
- **真实草案结构→签署件结构CPU正负例**：`review --stage g0`自动产出`engineering/g0_signing_fixture_check_20261016.json`（`75d7ccb4…`）：正例（真实草案转换+合成审阅块→实际验证器`accepted`）、负例三件（交换file/object→`rejected`；损坏文件SHA→`rejected`；损坏对象SHA→`rejected`，错误文本各附）；夹具只存在于自动清理的TemporaryDirectory，未写release/；旧草案未覆盖。
- 电池用例`g0_guards_and_signing_conversion`（正例经真实转换函数+新增三个锚点负例）14用例中全过。

### B. 正式入口实时依赖门与每片图像预检（已修）

- 新模块`preflight.py`：`run_score`在任何worker启动前执行7项实时核验——①当前源码成员集+逐文件SHA对封存快照（单修订）②协议文件+对象SHA ③原包28成员+manifest/config（经原`load_pack`在仅包PYTHONPATH的隔离进程重验）+封存pack_manifest逐成员比对 ④视觉CSV+桥+V_official JSON SHA ⑤成员表5313/`members_sha256`/计划与成员序 ⑥实际解释器与关键包版本（新env_probe实跑对比，含torch/ultralytics/PIL/numpy/cv2/cudnn/transformers/GPU名+驱动；**Windows 26100/26200按已披露双口径接受并双值记录，其他版本变化拒绝**；pip check仅记录不设门）⑦GPU型号/驱动/当前owner（WDDM语义，material占用即拒）。
- **每片开始前**按显式成员名单对512图逐张重哈希（`_verify_shard_images`），失败在worker之前拒绝。
- 电池用例`runtime_preflight_gates`：7类漂移负例逐一断言入口拒绝且**worker调用数=0**；正例（干净环境）证明门放行后确实到达首个worker。

### C. VERIFIED复用、merge与accept统一收据身份（已修）

- 统一校验器`_validate_shard_attempt`（`score_stage.py`）：预期seed/shard/model/成员/参数/G0身份（现算）、state与receipt完整identity相等、attempt命名、receipt状态与**自哈希**、CSV严格成员/顺序/有限值+记录SHA、**worker spec**（模型/图像列表/out_dir/device/task id）、**worker runner回执**（dict与文件一致、导入源在包内、task id、成员数、names/csv/model三SHA）、**worker日志**闭包；复用、merge、accept三处全部调用（accept另以**真实已签G0**重建身份逐片比对）。
- 负例`receipt_closure_negatives` 9类：错误模型SHA/seed/成员SHA/状态/无效自哈希/错误worker task/spec图像/产物CSV损坏/日志缺失——**全部拒绝且worker计数不增、site保全**；有效片复用正例不重算。
- **R探针原样回放**：`engineering/r_cache_probe_replay_20261016.json`（`9c503c5f…`）——R的畸形夹具（错误模型SHA+seed999+`NOT_VERIFIED`+无效自哈希，state身份与CSV哈希正确）现在被**拒绝**（`REJECTED_BY_UNIFIED_VALIDATOR`），worker=0；同文件第二节证明签署格式（转换后`comparison_sha256`=文件SHA）。

### D. SCORED落盘与损坏缓存处置（已修）

- 父state与attempt**一致进入SCORED后再独立验证晋级**（落盘后中断可经SCORED复验通道恢复）。
- 缺失/损坏/错身份SCORED缓存：标记`STALE`、保全现场、**抛错停止**；`STALE`状态追加显式人工清障门（不清障不得重试），**绝不自动新建GPU尝试**。
- 电池`recovery_engine_battery`：中断注入（SCORED落盘后中断）→复验恢复**无新worker**；损坏SCORED拒绝+无attempt2+STALE冻结；FAILED保留+显式重试；RUNNING锁+显式接管；图像篡改在worker前拒绝（worker=0）且恢复字节后可跑。
- **RUNNING接管**：仍为内部函数支持，CLI未提供——按R指示**不宣称CLI已覆盖**，作为交接项留给R/后续需要时处理。

## 3. 勘误与序列更正（并入source_diff_bridge的errata段）

- pip check：旧记录退出2带工具栈为如实披露；R补核退出0（`pip_check_20261016.log`）；未重装依赖、不改旧记录。
- B17措辞：实为**4个正类来源+5个负类来源后按固定哈希序补齐9/8**（旧报告"15家族后"不实，名单本身正确不变）。
- 序列：**`accept --independent → package --prepare-only → review --stage g1`**（旧执行报告§8漏了`package --prepare-only`）；G1前CPU交付闭环。

## 4. 本次修订自测与边界

- 电池：`inputs/cpu_battery_receipt_20261016.json`（`51c3baa0…`）**14/14过**（含上述全部新用例）；pytest：8过1跳（CUDA项按无GPU使用跳过；log `1ae181f9…`）。
- 关键收据SHA：prepare `cde57e64…`、verify inputs `1ac40317…`（12/12）、sourcediff `8ba4fb70…`、anchor复用comparison `24a3c8b8…`、verify engineering `c8ca742e…`（10/10）、签署夹具`75d7ccb4…`、探针回放`9c503c5f…`、新草案`b5999220…`。
- 边界：本轮未运行`score/merge/derive/accept/package`任何一步；未使用GPU；正式F效果仍未知（144锚点YN值仅1非零的覆盖限制照旧）。§3.5：G0通过后才执行33片正式YN评分；原"15分钟"仅为外推，不作承诺。

## 5. 待R与后续序列

1. **请R复审attempt2**：重跑/抽验上述证据与新旧diff；若通过，按草案字段指南签`release/G0_F_official_20261016.json`（`anchor.comparison_sha256=24a3c8b8…`文件SHA；`anchor.comparison_object_sha256=3986f75c…`；`draft_unsigned_sha256=b5999220…`）。
2. 签署后：`score`（33片，入口先过7项实时门，逐片512图重哈希）→`merge`→`derive`→`accept --independent`→`package --prepare-only`→`review --stage g1`→R签G1→最终打包（CPU交付闭环，不重复GPU）。
3. 不自动登记新候选、不切N3默认；当前最高官方显示AND 0.5973保全。
