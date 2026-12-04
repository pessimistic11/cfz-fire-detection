# F_official G0独立复审与CPU修复要求

日期：2026-10-16，北京时间。复核者：Codex R；独立于执行侧。依据[完整任务书](../../F_official工程与正式推理完整任务书_20261016.md)、[执行报告](F_official_G0材料执行报告_20261016.md)及实际源码、原始CSV、封存文件开展审核。

**裁决：`REVIEW_NEEDS_CPU_FIXES`。数值与输入核验通过，当前不签正式G0、不批准正式5313评分。** 阻断项为身份门和恢复控制流，可通过CPU修复和复验闭合；保留48张工程GPU证据，不要求重跑锚点、重新训练或更换模型/阈值。

原执行目录：`F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016/`。

独立复核目录：`F:/AI/fire_project/reviews/f_official_g0_review_20261016/attempt1_20261016/`，含证据核验、可复算缓存负例、pip check补核与`G0_review_20261016.json`。该review是退修裁决，**不是**`release/G0_F_official_20261016.json`；不得拿它作为正式放行件。

## 1. 已通过的核验与可复用证据

独立逐项核对15份草案证据、9类源文件与封存副本、20份当前源码、28份原包成员、5313张正式图片和48张工程图片；5599项身份/成员/数值检查通过，48张EXIF转置后像素指纹亦精确一致。

- 原新源码release：`e4ac25d3b75f06d2a76f7a5e0bf3b9b89a4ef7f15323407ae4002dfeacbb0824`。
- 原unsigned草案文件SHA：`29cba9a22f9b557a1380317ae474add8a5f2d3a8bfbf490785f3d88e6b754b03`。
- 原协议文件SHA：`60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe`。
- A31/B17从三seed原始CSV独立复算，单seed、YN均值、视觉复用及融合最大差均0，标签差0。
- B17成员与顺序、9正8负、来源覆盖及排除A31均符合固定规则。
- 三份真实YN检查点均在CPU加载核验：`names={0:'fire'}`、单类、stride为8/16/32；未做模型前向。
- 当前运行根未发现正式`scores/merged/candidates/acceptance`产物；不能声称已得到F正式结果。

**核验范围限制：**144个锚点YN值仅1个非零（A31、seed20260723、0.1268913894891739）。这支持新旧实现等价，但真实强检测响应覆盖较弱，不能写成“检测效果已验证”。本项不据此改模型、换锚点、改阈值或自动追加GPU测试；正式F效果未知。

## 2. 四项CPU阻断修复

### A. 区分对象SHA和文件SHA，测试实际签署件格式

`review_materials.py`生成的`anchor.comparison_sha256`来自比较对象内部的对象哈希；`score_stage.py:100`却与文件SHA比较。当前分别为：

- comparison对象SHA：`d656b6fbe340f4f8f5ec2e195289357d1acfaf1b6ae797614c351d9f9df6b0ec`。
- comparison文件SHA：`14696761d14a0f844ed6f4078e4db2e12238445f002c162cb9e4e0f88dc1af82`。

直接照抄现草案签署会被正式入口拒绝。修订材料须明确两个字段的含义，签署件按实际验证器绑定文件SHA，同时保留对象SHA；增加从真实草案结构转换到签署件结构的CPU正例，以及交换/损坏两个SHA的负例。测试签署夹具只在隔离临时目录生成，不落正式release路径。旧草案不覆盖。

### B. 正式入口核验实际运行依赖

`score_stage.py:69`只重哈希旧环境/源码绑定JSON；`run_score`未核当前源码与封存副本、当前运行依赖、原包全部成员及当前GPU占用。图片直到merge才重哈希。

最小要求：正式入口在启动worker前核当前源码成员集与逐文件SHA、协议、原包28成员及manifest/config、视觉CSV与桥、成员表/计划、实际解释器与关键包版本、GPU型号/驱动及当前owner；每片开始前按显式成员名单核图片SHA。错误应在任何新worker启动前拒绝。Windows26100/26200采用已经披露的双口径证据，不能机械拒绝，也不能伪造环境相同。

增加源码漂移、包代码漂移、环境核心字段变化、视觉源变化及图片变化负例，并断言worker调用数为0。旧记录文件本身哈希正确不能代替实时依赖正确。

### C. VERIFIED复用、merge与accept统一核收据身份

`score_stage.py:213`复用仅比较`state.identity`与CSV SHA，未核收据identity、状态及自哈希；merge和accept也未补齐。R在临时目录保留正确state与CSV，将收据改为错误模型SHA、seed999、状态`NOT_VERIFIED`、无效自哈希，原`run_shard`仍返回`reused=true`。

统一分片验证器至少检查：预期seed/shard/model/成员/参数/G0身份，state与receipt完整identity相等，状态和收据自哈希正确，CSV严格成员/顺序/有限值，以及实际worker spec、worker回执和日志的身份/产物SHA闭环。复用、merge、accept均调用；不能只在最终独立算术中验证分数。

增加错误receipt模型/seed/成员/状态/自哈希/spec及产物负例；保留有效片复用正例，并断言不会重算。补充实测脚本与结果位于独立复核目录的`cache_probe_20261016.py`和`cache_probe_result_20261016.json`。

### D. 修正SCORED落盘和损坏缓存处置

`score_stage.py:275`仅写attempt为SCORED，父state仍为RUNNING；在落盘后中断会失去正常SCORED恢复通道。`_promote_scored`遇到损坏缓存标STALE后返回None，调用方自动启动新worker；`battery.py:384`还把这种自动重算当作正例，与任务书“损坏缓存停止”冲突。

修复要求：父state和attempt一致进入SCORED，再独立验证晋级；缺失/损坏/错身份缓存必须明确停止并保全，不自动新建GPU尝试。CPU电池用中断注入证明SCORED可复验恢复；损坏缓存拒绝且worker计数不增加；FAILED重试必须保留原尝试并显式进行。

RUNNING接管当前仅内部函数支持，CLI未提供。可以新增有存活核验和显式确认的恢复命令，或明确RUNNING中断交R处理；不强制为本轮开发复杂接管工具，但不得宣称普通CLI已覆盖。

## 3. 允许的修复范围与交回材料

1. 只修上述非数值门、状态/恢复、测试和签署格式；原三YN权重、原包代码、PIL/EXIF、batch16/rectFalse/FP32/TF32双关、普通sum/3、视觉概率源、融合和唯一阈值不变。
2. 保留旧源码快照、草案、报告及现场。修订代码另行封存，提交完整diff、新源码身份、输入绑定和非数值证据复用桥；不能改完源码仍引用旧release冒充同一版。
3. 复用原48张GPU参考与新路径分数，绑定其完整SHA，证明实际数值worker、锚点名单、模型和数值路径文件未变。若仅这些CPU修复，不重跑GPU；若确实改了数值路径，先交R判断，不能擅自宣称等价。
4. 交一次完整CPU修订材料：A实际签署结构正负例、B运行时漂移门、C完整收据负例、D中断/损坏/有效恢复与worker计数，以及新旧源码/证据桥。R复审后再签实际G0。
5. G0通过后才执行33片正式YN评分；正式首512片作为有效结果替换ETA，原15分钟估计仅外推，不能当承诺。
6. 后续顺序须包含`accept --independent → package --prepare-only → review --stage g1`，G1前准备CPU交付闭环；G1接受后最终CPU交付，不重复GPU。执行报告§8漏了prepare-only，应在新交接中纠正。

## 4. 两处材料勘误及环境补核

原环境记录`pip check`实际退出码2并有异常栈。R用同一解释器另跑一次CPU补核，返回**0 / No broken requirements found**；日志为独立目录`pip_check_20261016.log`。这是补核，不改旧记录、不重装依赖，不能说旧执行时已通过。

B17“15家族后”文字不实：实际正类覆盖4个来源、负类5个来源，再分别按固定哈希顺序补足9/8。实际名单正确，无需重新选图或推理。

本复审未启动正式评分、未GPU前向、未训练/云端/付费/平台上传，未修改原20源码、模型、原报告或旧封印。当前最高官方显示AND0.5973保全。

## 5. 可转发执行agent

> G0独立复审为REVIEW_NEEDS_CPU_FIXES，当前不要启动正式评分。数值/输入与48图证据已通过，全部保留，不重跑GPU。按本报告A–D只做CPU非数值修复：文件/对象SHA区分，正式入口实时依赖门，复用/merge/accept收据完整身份校验，SCORED正确落盘且损坏缓存拒绝。保留旧草案与源码快照，提供新封存、diff、原GPU证据复用桥及真实正负例/worker计数；一次性交R复审后才取得实际G0。后续G1前先package --prepare-only。模型、batch、视觉源、融合与阈值均不动，不自行开云或上传。
