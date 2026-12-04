# F_official工程与正式推理完整任务书

日期：2026-10-16，北京时间。用途：由用户交给另一agent执行；R负责独立复核。本书只处理**已冻结的F_official**，完成本地工程、一次正式YN评分、视觉概率复用、验收与交付；不训练新模型。

**编写时状态：**原F模型包已存在且核验通过，正式视觉评分已存在；新复用模块及指定运行目录尚未创建，没有F正式5313结果。本次只完成任务书、机器协议及只读核验，未运行GPU或启动云主机。收到用户派发本任务后，执行agent可按本书开展本地工程；正式测试评分须R签G0，用户上传须结果通过G1及交付闭环。

## 1. 目标、边界与最终交付

完成一个固定候选的官方整数JSON，并判断它是否值得占用提交名额。当前最高官方显示成绩是V_AND **0.5973**；F内部OOF的0.906491仅是历史内部验证，不能承诺比赛分数。

交付内容：

1. 5313图×3个YN模型的原始评分、成员/模型/源码/环境身份及每片状态；
2. 逐图三seed分数、YN均值、冻结视觉概率、F融合分数、固定阈值及标签；
3. 官方`{原文件名:整数0或1}` JSON、有火/无火数量、与已提交结果的逐图去重；
4. 独立全量复算、严格JSON正负例、G0/G1签署及提交建议；
5. 对任意新图片仍能离线运行完整F的模型包/原包引用与新的交付映射，不把本次测试分数表当作模型；
6. 完整运行日志、真实用时、失败现场、交接记录。

不改变三权重、视觉模型、融合权重或阈值；不使用测试标签/人工判断改结果，不追加其他F阈值，不用N3分数冒充YN，不重跑5313张视觉前向，不自行租用/重启云主机或上传比赛平台。

## 2. 冻结协议与目录

机器协议：[protocol_20261016.json](../../configs/f_official_score_reuse_20261016/protocol_20261016.json)。文件SHA256：

`60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe`

执行agent先核协议SHA并保存输入封存；不能只复制文档中的缩写。新代码：`scripts/f_official_score_reuse_20261016/`。新运行根：

`F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016/`

建议子目录：`inputs/`、`engineering/`、`release/`、`scores/seed<seed>/shard_<nn>/`、`merged/`、`candidates/`、`acceptance/`、`delivery/`、`logs/`、`handback_20261016/`。

运行根存在时先确认owner、状态与身份，不覆盖、不删除。有效片可以恢复；失败片写新的子attempt并保全原件。新文档使用日期后缀。官方数据、N3、历史dirty改动、原包及旧计划全程只读。

## 3. 已实物核对的输入

### 3.1 原生产包

```text
F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official
```

| 对象 | SHA256 |
|---|---|
| 包逻辑身份 | `4cf9928920a3ceac06c7bba13d918caa2b2e63c248fb9b0d750fee26d1e09bf1` |
| pack_manifest_20261007.json文件 | `1e4a26a8ed58cd5c71114c2a35891c7bb3429da15606e088170bf716f8e53e5e` |
| pack_config.json文件 | `6d25cbd25373ec182f944a0c8981d63f49a6746568c8d3dbff4e724856b0dfb5` |
| models/FINAL_YN_seed20260721/last.pt | `574fb528331906c29bac428e07863ff6cdd3117dadb28f63ae5939bdf6e19840` |
| models/FINAL_YN_seed20260722/last.pt | `c4a4f587fcfaf7871b8798c34e2823e24cf5de8c444f7afb55e3c2b812abf3ec` |
| models/FINAL_YN_seed20260723/last.pt | `03483e5ed11e25250a0c08277b78e34de034974aeb229c24ca96e6d9d9548326` |
| models/FINAL_VISUAL/last.pt | `ccfb5614a3b3629065370706f868bbc0632fdaa62f851c1a63e7561e7bb97b54` |
| vision_weights/model.safetensors | `fcd690bc85ff3e26308b41467de7871b8a22dc5e28ca64f67cde13bee8dea215` |

本次原包28/28成员大小及SHA核对通过，包内21份代码与当前仓库逐字节相同。执行时仍应重新验证原包，检查manifest内`config.candidate=F_official`、三seed顺序及阈值。

**原包执行配置来自manifest内的config。**不要只验证另一个`pack_config.json`就认为执行配置一致。原逻辑包哈希使用原F的JSON序列化口径；应调用原`predict.load_pack`或精确复现，不能套用N3的compact JSON哈希。

关键原代码位于`<原包>/code/scripts/...`，其完整SHA已钉在机器协议。新工具启动须记录实际导入的`__file__`及子进程解释器；当前仓库与包相同不代表以后可以任意导入仓库新版。

### 3.2 唯一正式视觉概率来源

```text
F:/AI/fire_project/runs/competition_day_20261014/B_inference/formal_attempt1_20261014/final/predictions_20261014.csv
SHA256 f2506df15b016a51393cb181d09dac58e041ba6ea3f699c19789800faa4012d9
```

源列严格为：

```text
file_name,old_visual_score,ext_visual_score,c1_score,threshold,label
```

**只取`old_visual_score`原始浮点值。**不能用C1均值、外部分支、二值label或已提交JSON代替概率，不四舍五入、不做温度/先验校正。

原合并回执为同目录`merged_run_receipt_20261014.json`，SHA：

`a520aaca166d4450d3c433d7b17f7ab75a50eb45fc9e0f051142714bcd17a36c`

复用检查须同时满足：5313成员唯一且完整、分数有限且在[0,1]、成员与官方图片SHA可经原片回执/manifest桥接；按原V_official阈值`0.014730332884937525`重算，与已接受V_official JSON逐图相同、1530正。对应JSON SHA为`6b558cb93fcd0ea993d8093823ca31cc201a10c78bc96a04b5574492293e938b`。

本次已核F与C1包内V_official共享的24个代码/视觉成员逐字节相同。prepare应写显式视觉复用桥，绑定上述输入、原模型与接受件；不能仅因列名相同就复用。

**精度披露：**旧V_official运行回执没有记录该分支实际TF32值，不能声称已观测为双关，也不能改写旧元信息。本轮沿用接受的视觉概率原值；下面YN的双TF32关闭要求只作用于新增YN worker。原完整F工程参考保持其冻结视觉入口，不为统一文字额外改它的数值配置。

### 3.3 正式图片和分片

使用同一官方5313成员与原11片顺序：

- manifest：`F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json`，SHA `733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7`；
- plan：`F:/AI/fire_project/runs/competition_day_20261014/A_engineering/chunk_plan_20261014.json`，SHA `939eb562e6e808b423df7991659e19579666c4bc231e0fc582ab7080856f75ee`；
- 成员内容身份：`472f3047e118341cf5a5f390f6d8ed45087dcdb4259342ddc81d8017393e7372`；
- 每seed：10片×512＋末片193，共11片；三个seed共33片。

按manifest显式路径读取并重哈希，不能递归扫描未知目录或凭basename跨目录猜图。不读blind/lockbox/private、凭据、.git内容或工具私密设置。

## 4. 唯一数值合同

```python
# 顺序固定20260721、20260722、20260723；均为Python float
yn_mean = sum([YN_seed20260721, YN_seed20260722, YN_seed20260723]) / 3.0
F_score = (yn_mean + old_visual_score) / 2.0
label = int(F_score >= 0.15372359783699113)
```

保持原普通`sum`，不改为`math.fsum`、numpy均值、logit平均或先二值化。F只有这一个阈值，不根据判火数量或官方反馈再选阈值。

YN使用原worker配方：640、FP32、`half=False`、`conf=0.001`、`iou=0.7`、`max_det=300`、`augment=False`、**`rect=False`**、实际batch16、matmul/cuDNN TF32均关闭、cuDNN benchmark关闭。单图分数为fire=0框最大confidence，无框才为0；图片错误、缺记录、NaN不能填0。

原worker的`_named_pil_sources`使用PIL＋EXIF转正并恢复filename，`_predict_named_batches`显式按16张切分。沿用这条路径，不套用N3的rect=True/全局尺寸适配器，不另写OpenCV加载来冒充同一前处理。

## 5. 最小工程实现要求

建议实现`prepare → verify → anchor → review → score → merge → derive → accept → package`。下面命令是**执行agent需要实现的CLI合同，目前新模块尚不存在**；先实现和CPU自测，不能把示例当成已有工具。

### 原接口应如何使用

```python
score_images(out_dir, last_pt, images, *, device=0, task_id='score')
# 返回({file_name: float_score}, rows)
```

原函数写`spec_score.json`、`score.log`、`scores_raw.csv`，CSV为`file_name,score`。每调用一次会新建子进程并加载模型一次，完成整次才落CSV。

本轮采用最小可靠包装：每seed每512/193片调用一次原函数，**33个worker、33次模型加载**。每图每seed的有效评分仍只有一次；512整除16，所以分片后的实际batch边界与完整5313原调用相同，末片193保留16×12＋1。不要声称只有3次模型加载；本轮不额外开发流式worker来省这点加载成本。

每片在外层补`RUNNING → SCORED → VERIFIED`与原子提交；记录协议、新源码、原源码/实际导入路径、环境、视觉源、模型SHA、成员/顺序、batch及参数身份。只有产物哈希和全部身份匹配才复用；`SCORED`重新校验后晋级，失败或中断目录保全。原函数同目录不能直接重跑；新子attempt重跑失败片并记录之前可能已发生的前向，不虚称失败前没有计算。

## 6. 分阶段执行与两个审核点

### P0：CPU准备与自测

1. 读取项目规范、状态、索引、本书及协议，记录Git状态但不改历史工作区。
2. 核原包28成员、三权重、原代码、视觉CSV/原合并回执/图片manifest与分片表。新增源码和协议封存，先记录再运行。
3. 建立视觉复用桥：按文件名对齐，校验5313分数与原V_official标签，记录原视觉模型/代码共享身份。
4. 创建正式成员表，逐图重哈希。源manifest维度或旧N3成员表可以只读辅助，不继承N3的G0/G1、source或scope。
5. CPU测试须覆盖：缺/多/重成员、bool/float/字符串/重复JSON键、NaN/Inf、错模型/协议/源码/视觉列、错误环境、阈值精确边界、普通sum算术、有效缓存复用、损坏缓存拒绝、SCORED未验收、失败不得就绪、有效正例必须通过。
6. JSON电池fixture与预期成员必须相同；保存拒绝原因，证明bool/float由类型门拒绝，不能被缺成员提前遮挡。不可只检查全部负例都失败而不检查正例。

输出`inputs_manifest_20261016.json`、`source_binding_20261016.json`、`environment_20261016.json`、`visual_reuse_bridge_20261016.json`、成员表、CPU测试回执和锚点清单。prepare不启动正式5313模型评分。

### P1：少量训练图工程验证

本地GPU使用前确认没有其他agent/游戏进程占用。默认解释器`F:/AI/fire_yolo/Scripts/python.exe`；保持现环境，不重装依赖。保存Python、torch/CUDA、ultralytics、Pillow/numpy/OpenCV、GPU/驱动、pip check及冻结代码的真实来源。Windows版本字符串同时记录UTF8/控制台口径及底层版本；已证实的26100/26200报告差异不能被机械当作模型改变，也不能伪造环境相同。

两组训练锚点，均在新GPU前向前固定：

- **A31**：沿用`A_engineering/chunk_plan_31_20261014.json`，SHA `625b7805289fe36d8992094a9b0082a5cc427ccd81b2c3438fc6e9e05dceb818`。**两片分别含16张、15张，不代表正负类别数量。**参考完整31路径与新16＋15路径批组一致。
- A31旧视觉源：`F:/AI/fire_project/runs/competition_day_20261014/B_inference/attempt4_20261014/merged31/predictions_20261014.csv`，SHA `de7ab71dda036339959b627184b3055324f43d2eb2ba86e526f8903880583bec`，取`old_visual_score`。
- **B17**：从官方1100训练清单排除A31后固定9正8负。各类别按`SHA256(UTF-8("F17|"+file_name))`排序，先从各可用来源族取一个，再按该顺序补齐配额；来源次序按source_family字典序。记录横竖/尺寸分布，不能看到模型分数后换图。训练清单为`data/n3_20260820/official1100_grouped_folds.csv`，SHA `30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d`；实际训练图路径按已知官方位置核SHA。
- B17覆盖原批组16＋1，与正式末片的尾批一致。工程专用视觉表从其**完整F参考**的`visual_score`投影，不去正式5313概率表里查训练图。

对每组：原完整F入口生成一次参考，保留三seed原始CSV、视觉分数、均值、融合与标签；新路径只跑YN，A31复用旧视觉概率，B17复用参考投影。逐seed/YN均值/视觉复用/最终F分数最大绝对差均**≤1e-6**，F标签差为0；输入解码像素与原helper精确相同。此判据在新F前向前固定，不依据观察结果放宽。原完整路径和新分片路径的不同进程模型加载也提供真实重载对照。

灰度/EXIF/小尺寸/横竖图前处理用训练图或合成工程fixture做CPU对照，不能对正式测试图人工判断标签。补恢复电池：有效片不重算、损坏片拒绝、旧G0/错scope拒绝、active lock不抢占、失败状态不成为就绪。

原完整F参考入口的实际命令示意：

```powershell
# $taskFAnchorList必须是新冻结的A31或B17绝对路径列表JSON
# $taskFReferenceOut必须不存在；两组分别用独立目录
& $taskFPython -m scripts.f1_candidate_delivery_20261007.predict `
  --pack $taskFPack --images $taskFAnchorList --out $taskFReferenceOut `
  --device cuda --batch 16
```

完整F的视觉入口须用`--device cuda`；YN-only传`device=0`。原完整入口`--batch`只是回执字段，不能靠它把真实YOLO batch16或视觉8＋8＋5改为8/1。

### G0：在此集中交R审核

只交一次完整材料：输入/新旧源码/环境/视觉桥、CPU正负例、两组参考与新路径原始CSV、逐seed和融合比较、像素/尾批/重载/恢复证据、真实耗时及正式ETA、unsigned G0草案。

R签`release/G0_F_official_20261016.json`，绑定全部身份及证据并批准当前batch16后，才可正式评分。执行方不得自签。工程出现错成员、NaN、哈希/像素/数值门不通过时保全并交R判断，不盲目重跑或永久宣布整个路线失败。

### P2：单次正式YN评分与CPU融合

1. 重新核G0、当前源码/原代码/模型/视觉CSV身份及GPU独占。
2. 三seed按21→22→23串行，每seed依原11片顺序评分。每片核实际文件名字/图像SHA/顺序，分数有限且在[0,1]，记录原spec/日志/CSV和外层收据。
3. 首个正式512片既是有效结果，也是吞吐测量，不另跑一份正式smoke。动态估算其余片时间并计入33次加载、解码、合并和回收；在日志中更新，后续只复用合格片。
4. 合并前核33片、每seed5313成员、全部身份一致；合并时复核图片字节与视觉源SHA，按文件名连接。禁止缺失填0、额外成员忽略或只按行号拼表。
5. CPU按原sum/3与固定公式生成合并CSV及单份F JSON，记录threshold距离与接近1e-5邻域成员，仅作工程观察，不因此改阈值/标签。

CSV列固定为：

```text
file_name,image_sha256,YN_seed20260721,YN_seed20260722,YN_seed20260723,yn_mean,old_visual_score,F_score,threshold,label
```

浮点使用可往返表示，未舍入值比较。输出`merged/F_official_scores_20261016.csv`与`candidates/F_official_20261016.json`。总有火＋无火必须等于5313。

### P3：独立验收与CPU组包

独立程序从33份原始seed CSV＋已钉SHA的视觉CSV重新计算，不调用主merge/derive实现；核每份原始文件SHA、实际身份与全部5313标签。严格检查重复、缺失、多余、bool、float、NaN，以及原F算术和固定阈值。对照所有已提交C1/V_official/V_external/AND映射及其SHA，标签完全相同则跳过重复上传。

CPU整理交付包：保全原完整F包28成员及manifest，固定阈值映射/结果/协议/代码封印/收据作为外层材料，不修改原成员。提供仓库外离线运行说明，任意新图片使用原完整F入口，不要求用户提供本次正式概率CSV。新复用工具是内部加速入口，不能独立冒充完整模型。

G0的完整F参考应已从原包绑定的代码运行，CPU闭环检查模型/代码字节相同后复用该GPU证据；**不为组包再跑一次相同GPU电池或重复正式视觉**。如果交付入口的数值代码改变，则不适用复用，先交R说明。

### G1：结果、交付与是否提交一起交R

交5313全量独立复算、三seed/合并/JSON SHA、正负数量、去重表、模型包与外层manifest/离线说明、CPU闭环、真实时长和G1草案。R同时裁决技术合法性与提交建议，签`acceptance/G1_F_official_20261016.json`。

此前已披露的评分前提成立时，可用条件上界`F1≤2×1295/(1295+F判火数)`筛除固定候选；若判火≥3042，不能胜AND0.5973；如果与AND同图同标签，也不建议占次数。此筛除不用于反选新阈值或拼接标签。不能把理论上界当成F实际成绩。

G1同意交付后，仅CPU完成最后只读副本/清单：`submission_ready_20261016/F_official_20261016.json`、SHA256SUMS、模型包与阈值映射。用户按真实平台余次和截止上传；agent不代传，不保证提分。

## 7. 需要实现的可复制CLI

以下是新模块交付时必须支持的接口，**先实现再运行**。使用项目根目录PowerShell，变量不得覆盖系统HOME等名称。

```powershell
$taskFPython = 'F:/AI/fire_yolo/Scripts/python.exe'
$taskFRun = 'F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016'
$taskFProtocol = 'C:/Users/34756/Desktop/人工智能挑战赛/configs/f_official_score_reuse_20261016/protocol_20261016.json'
$taskFPack = 'F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official'

& $taskFPython -m scripts.f_official_score_reuse_20261016 prepare --protocol $taskFProtocol --run-root $taskFRun
if ($LASTEXITCODE -ne 0) { throw 'F准备失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 verify --run-root $taskFRun --stage inputs
if ($LASTEXITCODE -ne 0) { throw 'F输入核验失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 anchor --run-root $taskFRun --device 0
if ($LASTEXITCODE -ne 0) { throw 'F工程失败，保全现场交R' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 verify --run-root $taskFRun --stage engineering
if ($LASTEXITCODE -ne 0) { throw 'F工程核验失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 review --run-root $taskFRun --stage g0
if ($LASTEXITCODE -ne 0) { throw 'F G0材料失败' }
# 此处停，等待R签署实际G0，执行方不填pass。
```

新G0签后继续：

```powershell
$taskFG0 = "$taskFRun/release/G0_F_official_20261016.json"
& $taskFPython -m scripts.f_official_score_reuse_20261016 score --run-root $taskFRun --g0 $taskFG0 --device 0
if ($LASTEXITCODE -ne 0) { throw 'F正式YN评分失败，保全现场' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 merge --run-root $taskFRun
if ($LASTEXITCODE -ne 0) { throw 'F合并失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 derive --run-root $taskFRun
if ($LASTEXITCODE -ne 0) { throw 'F JSON派生失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 accept --run-root $taskFRun --independent
if ($LASTEXITCODE -ne 0) { throw 'F独立验收失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 package --run-root $taskFRun --prepare-only
if ($LASTEXITCODE -ne 0) { throw 'F CPU组包预检失败' }
& $taskFPython -m scripts.f_official_score_reuse_20261016 review --run-root $taskFRun --stage g1
if ($LASTEXITCODE -ne 0) { throw 'F G1材料失败' }
# 此处交R，不自行将PENDING包标成可提交。
```

G1接受后，`package --run-root $taskFRun --g1 <实际签署件>`只作CPU最终闭环/只读副本，不重复GPU。源码和协议CLI都应拒绝错误scope、缺签、错签/执行方自签、依赖变更及未知候选参数。

## 8. 工时、效率、费用与停止条件

本地CPU实现/自测建议预留1–3小时，工程前向与材料整理预留约30–60分钟；这些是工作窗口，不是实测承诺。正式YN用时由首512片替换，包含33次worker加载和图片解码，不把旧N3的7.2分钟估算套来。正式阶段新增工作只有三YN评分，省掉全量视觉约55分钟的历史本机参考成本；实际节省以本次日志为准。

执行agent每30–60分钟报告完成片数/阶段、实际用时、磁盘、下一动作与剩余估计。无需常驻高频看门狗；只有出现失败或需要R审核才打断用户。GPU要和N3四倍CPU任务分开：四倍路线不应占GPU，F为唯一GPU owner。休眠/游戏/其他计算导致中断时保留状态，不抢占未知进程。

若实际时间不足以在截止前完成正式评分＋验收＋交付，就不启动剩余阶段。建议10月17日20:00仍未闭合工程时，停止新长程GPU任务并保全现有AND，按平台实际截止留出上传/下载核验时间；不要假设未用次数跨日累计。

遇到OOM、NaN/Inf、图片损坏、成员/哈希错配、错误视觉列、预处理不同、数值/标签门不通过：停止当前阶段，保全日志与原始分数，交R一次性判断；不自动减batch、换精度或重训。若只是非数值工程bug，修复后新增源码身份与证据桥由R核定已完成有效数据如何复用，不默认重跑整套GPU。

不自行开云。若本地确实不可用，先完成CPU准备，向用户提出实例/费率/数据盘/预估范围；新付费执行须确认，旧200元规划不等于任意开机授权。

## 9. 两次交回材料模板

**G0报告**：任务ID/目录、协议/原包/新旧源码/输入/环境完整SHA、48张训练锚点清单与像素、三seed原始评分和比较、旧视觉复用差异、F标签差、CPU负例/恢复、用时/正式预测ETA、未启动正式声明、G0 unsigned草案。

**G1报告**：33片VERIFIED和身份一致性、15939有效seed行与5313融合行、二次图片/视觉哈希、固定sum算术和阈值、严格JSON、独立复算、正负数、全已交候选去重、条件收益筛除、包成员/入口/阈值/JSON映射、CPU闭环、真实时长、GPU任务已退出、G1 unsigned草案。

每阶段交接写下一允许动作和禁止动作，不留“执行完自行继续”歧义。交付前运行`python scripts/project_maintenance_20261002.py --links`及新报告直接链接检查，不扩历史白名单，不移动旧交接文件。

## 10. 可直接粘给执行agent

> 请执行《F_official工程与正式推理完整任务书_20261016.md》，以SHA `60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe` 的新协议为准。先实现独立日期模块，原F包/官方/N3均只读。本地先做CPU准备与测试，再以原完整F对照A31＋固定B17训练锚点，YN-only沿用原score_images/rectFalse/batch16/FP32，交完整G0。R签后才跑三YN×11正式片，复用已接受5313 old_visual_score；普通sum/3、等权融合、唯一阈值0.15372359783699113不变。正式结果独立全量复算、CPU组包后集中交G1，不自签/不代传。不要拿N3权重或分数替代YN，不重跑全量视觉，不新增阈值，不自行开云；GPU与其他owner协调独占。33片方案真实会加载模型33次，按实际计时；保留失败现场并复用身份有效片。当前最高AND0.5973保全，技术通过后也须判断是否值得占提交名额。
