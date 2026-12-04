# F_official CPU修订独立复审修复与G0正式放行

日期：2026-10-16，北京时间。复核者：Codex R。审阅[CPU修订交回材料](F_official_CPU修复修订交回R复审_20261016.md)、[上一轮退修要求](F_official_G0独立复审与CPU修复要求_20261016.md)、实际代码和原始证据，并直接补齐两处残余CPU门。

**最终裁决：`REVIEW_PASS`，实际G0已签并通过正式验证器。执行agent可以从新目录的`score`阶段开始正式33片YN评分。** 本次未运行正式评分或GPU前向，不代表F效果通过；官方成绩仍未知。原48张GPU对照已复用，不重跑。

## 1. 唯一批准目录、源码与签署件

唯一执行根：

```text
F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt3_Rfix_20261016
```

正式G0：

```text
<上述执行根>/release/G0_F_official_20261016.json
SHA256 c433790d7f7199bed9364cf0355b4e73b6841ffba15510d633a9338c0baa50f8
```

| 身份 | 完整SHA256 |
|---|---|
| 最终23份Python源码release | `9bc6cbcf0a0b6d1275a3fe8744f17b0e551bca4f723b069b964b48d375779301` |
| 新unsigned草案 | `c1f9a42a2ec84efd549ad9a13a0d9db26072e5077e4a1ff8db3c5b313b2ca512` |
| 新source_binding文件 | `507177d6e6ffd4d3f38596ec491c5957c659ab120d921679430ea764218a8751` |
| 新旧源码diff桥 | `4027180527307f2407bccf6cb93c208b13f064ceb04a1019623cf89347c6e4f0` |
| 新comparison文件 | `44d243f431157c41a03be7246d87fd41f9d06c2408c74b8b618bf13fc5246e7c` |
| 新comparison对象 | `b1e7350bd2b8ca57c4826903bf3303c4be06b5aebeea6213fee93440fc5fd4dc` |
| 实际7项runtime preflight回执文件 | `ce8a1039c136ae22b73f2e9a9c97466605e18a51612c4b15a9e3b1b6eecb0861` |
| 原固定数值协议文件 | `60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe` |

旧attempt1/attempt2及其源码快照、草案、报告、GPU证据完整保留。**不能继续用旧目录命令或旧source release启动，也不必重新prepare或anchor。** 新G0只批准上述新根和当前封存源码；依赖变更时入口拒绝。

## 2. 四项退修已闭合，R直接补齐两处遗漏

A：草案明确file/object双SHA，签署转换绑定文件SHA、保留对象SHA。实际结构的1正3负签署夹具通过，最终正式签署件亦通过`validate_g0`，不再依赖手工照抄错字段。

B：正式入口7项实际检查通过：当前源码、原包28成员、协议、视觉源/桥、成员/计划、实时环境、当前GPU owner；每片启动前显式图片重哈希。执行侧实现漏了Python和transformers实际版本，R在`preflight.py`最小补齐，同时拒绝关键字段缺失；Windows26100/26200保留已披露双口径。

C：VERIFIED复用、merge、accept均核统一收据身份和worker工件闭环。R用上一轮原始探针脚本逐字节原样回放，当前正确拒绝错误模型/seed/状态/自哈希，未启动worker。另发现SCORED晋级未比父state身份；R在`_promote_scored`中补齐，正确receipt也不能掩盖错误父state，错配走STALE保全并停止。

D：父state/attempt一致落盘SCORED；损坏/错身份缓存拒绝，不自动新建worker；正确SCORED可无计算晋级恢复。RUNNING接管仍是内部接口，CLI未提供；发生此类中断先交R，不能擅自清空状态或宣称CLI全自动恢复。

R只改`preflight.py`、`score_stage.py`及定向测试。未改三YN权重、原包代码、PIL/EXIF、batch16、rect=False、FP32/TF32设置、旧视觉概率、sum/3、融合或阈值。5份数值路径文件与最初GPU证据版逐字节相同，源码diff桥保存完整差异。

## 3. 实测验收与证据目录

- attempt2证据层独立250项通过：17件草案证据、封存源码/diff、28包成员、12份旧原始CSV、48张图字节及像素，三seed/均值/视觉/融合均0差、标签差0。
- R最小补丁定向测试独立运行：55通过、1跳过；跳过原因是未设置`F_BATTERY_RUN_ROOT`。
- 新attempt3完整prepare：5313张字节重哈希、14/14 CPU电池、**56/56 pytest通过，0跳过**。
- 新attempt3输入verify：12/12；工程复用verify：10/10；真实草案签署夹具：1正3负通过。
- 新attempt3实际runtime preflight：**7/7通过**，包含真实环境探测与原包重核，未做模型前向。
- 最终G0落盘后再次调用正式验证器通过；未创建正式`scores`目录。

独立审核物证目录：`F:/AI/fire_project/reviews/f_official_g0_review_20261016/attempt2_20261016/`。包含`R_CPU_minimal_patch_receipt_20261016.json`、完整diff、`original_R_probe_replay_on_final_source_20261016.json`、`G0_signed_validation_20261016.json`及证据复审。

新执行根内保存prepare、14组电池、56项测试日志、新旧源码桥、原GPU证据字节拷贝、comparison复用桥、10项工程verify和真实runtime preflight。G0共绑定原17件新草案证据及6件独立补充证据。

材料勘误：执行报告称attempt2“8过1跳、CUDA项跳过”，实际`pytest_prepare.log`为**9 passed**，该版唯一可跳过项是未设battery根时的收据读取测试，未包含CUDA测试。此次新attempt3为56 passed，无须任何GPU测试。证据复审脚本首版曾漏像素指纹`shape|dtype|`前缀，按冻结口径修订后全过，首版保留；未改模型输入或像素。

144个锚点YN值仅1个非零的覆盖限制继续保留。这是有限工程等价证据，不能宣称检测效果已验证或正式F分数会提升。

## 4. 交执行agent的下一允许动作

在项目根目录使用以下命令。**只从score开始**，三seed×11片串行；原视觉5313概率复用。首512片是有效正式结果，并替换原15分钟外推ETA。保持当前源码，不再修代码或重新封印后照用此G0。

```powershell
Set-Location -LiteralPath 'C:/Users/34756/Desktop/人工智能挑战赛'
$taskFPython = 'F:/AI/fire_yolo/Scripts/python.exe'
$taskFRun = 'F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt3_Rfix_20261016'
$taskFG0 = "$taskFRun/release/G0_F_official_20261016.json"
if ((Get-FileHash -LiteralPath $taskFG0 -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'c433790d7f7199bed9364cf0355b4e73b6841ffba15510d633a9338c0baa50f8') { throw 'G0 SHA不一致' }

& $taskFPython -m scripts.f_official_score_reuse_20261016 score --run-root $taskFRun --g0 $taskFG0 --device 0
if ($LASTEXITCODE -ne 0) { throw '正式评分停止，保全现场交R' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 merge --run-root $taskFRun
if ($LASTEXITCODE -ne 0) { throw '合并失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 derive --run-root $taskFRun
if ($LASTEXITCODE -ne 0) { throw 'JSON派生失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 accept --run-root $taskFRun --independent
if ($LASTEXITCODE -ne 0) { throw '独立全量验收失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 package --run-root $taskFRun --prepare-only
if ($LASTEXITCODE -ne 0) { throw 'CPU交付预检失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 review --run-root $taskFRun --stage g1
if ($LASTEXITCODE -ne 0) { throw 'G1材料失败' }
# 到此停：交回R，执行方不自签G1，不自行上传。
```

上面是首次执行顺序。若CPU后续阶段已有效完成，不整段机械重跑或覆盖文件；按状态交接。有效分片允许按身份恢复；STALE/RUNNING或参数、源码、环境变化须保全并交R。不减batch、换精度、重训、重跑全量视觉或追加F阈值。

## 5. G1交回要求与当前边界

交回33片VERIFIED/15939有效seed行、5313融合行与单份JSON、正负数量、完整SHA、相对已提交候选的去重/差异、独立逐图复算、CPU组包预检、实际耗时和unsigned G1。R会同时判断技术验收与是否值得占提交次数；原条件判火数筛除前提仍须披露，不把理论上界当实测成绩。

本次审核/补修仅CPU和设备元信息读取，未GPU前向、未正式评分、未训练、未连接云端/付费或上传平台；N3默认与当前最高官方AND0.5973保持原状态。下一实际GPU工作由执行agent在本地按本G0开展。

当前状态与文档索引已同步。交付链接检查：2255份文件、467个链接，`errors=[]`、退出码0。
