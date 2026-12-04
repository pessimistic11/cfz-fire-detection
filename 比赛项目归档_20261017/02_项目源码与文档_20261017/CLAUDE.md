# Agent 启动规则

更新：2026-10-17。**最新：比赛结束，归档模式。**先读docs/coordination/比赛项目归档与恢复导航_20261017.md、当前状态和索引。旧训练计划/交接/付费范围均非新执行授权；不自动开机、训练或提交。保留未提交改动、官方数据/N3/冻结计划/失败现场；原模块与被引用资产不迁移。私密/受保护区域不读取或上传，新文档仍带日期。下文为历史启动演进记录，以本条赛后状态及用户最新任务为准。


更新：2026-10-11。用户最新指令优先。

**当前入口：**外部v2全链（D→E→F→G→H）已完成并收尾：H生产fit ALL_official1100 VERIFIED、R4生产交付独立复核**ACCEPT_FOR_DELIVERY**（`4242aefc…`）、平台补核31/48图通过、V_external独立生产候选已登记、完整tar闭环179/179；云主机已关机。读[R4生产交付独立复核](docs/coordination/reports/metric_advancement/R4_外部v2生产交付独立复核_20261011.md)与[V_external独立生产候选登记](docs/coordination/reports/metric_advancement/V_external独立生产候选登记_20261011.md)；不重跑已完成矩阵、不切N3默认、不自行开机；正式测试入口另行核定。原20261007计划保持旧封印依赖字节。

先读[项目规范](docs/coordination/项目规范_20261007.md)、[当前状态](docs/coordination/项目当前状态_20261007.md)和[文档索引](docs/coordination/文档索引_20261007.md)，再读任务涉及的冻结协议及[目录与资产索引](docs/coordination/项目目录与资产索引_20261007.md)。
新叙述文档后缀为_YYYYMMDD，修订号在日期之前；固定README.md、AGENTS.md、CLAUDE.md正文写更新日期。官方原件和历史运行依赖不批量改名。
交付前运行python scripts/project_maintenance_20261002.py --links，失败则修复命名/入口链接，不为绕过检查扩充白名单。

P3矩阵90/90、50角色评分与select/evaluate/accept/回收全部完成，内部F1 0.870897、Recall 0.921296，KEEP_N3。读[P3收尾](docs/coordination/reports/metric_advancement/P3收尾验收与交接_20261006.md)及[结果复审](docs/coordination/reports/metric_advancement/P3正式矩阵结果复审与推进判断_20261006.md)。原启动交接仅历史证据，不能再次开跑。
旧30元矩阵GPU预算已执行收尾，估算16.7元非账单，存储及此前另计；不重复申请。旧P3的Dij证据链用事后清单补齐，旧runner内层Eo哈希记录/验收盲点不追写旧冻结记录、不直接复用；rev2已用修正后的Dij接口通过本次核验，不重复开跑。已有DINO/局部/困难负区域/难负实验也均结束KEEP_N3。
YOLO双臂复审发现校准不对称及挖掘间接外层依赖；读取其勘误再引用机制结论。原局部失败现场保留；正确核验入口是scripts.local_fire_patch_r1_20261001.acceptance与verification_attempt2。

N3三seed权重和比赛阈值0.03267567345冻结；F1 0.889130、Recall 0.946759为来源内部OOF。历史0.9745失效；演示0.283是独立设置；工程测试、训练自评、AI可见性观察不能冒充官方指标或改标。
不得修改官方1100图、图像级/框标签与来源划分；保留N3默认提交入口。所有模型选择在正式测试前冻结，测试集不用于调参。

查看Git状态，但不清理、回滚、stash、批量暂存、提交或自行创建分支。移动前有验证快照与逐项清单，目标存在则停止；未知资产不动，不删除历史或缓存。
不访问blind/lockbox、private、凭据、工具私密设置或未知联接内容；Git现场通过命令记录，不直接读取.git。大型模型/特征/运行/上传包放F:/AI/fire_project的日期目录，日志不得暴露凭据。

未来方案按用户最新偏好优先官方F1，Recall作并列参考和报告；拟议晋级F1≥0.894130，取消独立Recall94%及FP<158门槛，首轮优先官方数据。预算/时间不再优先，但新付费阶段事先估算并确认。旧4小时约束仅属旧实验，不能永久覆盖最新用户要求。
这些未来偏好不是额外实验授权；本次核验整理不启动新训练或官方测试推理。新付费阶段另按范围实测估算确认，不自行重启/租用主机。当前200元GPU规划、170元预警、20元生产回收预留，存储单列，不沿用旧30元范围。
省赛匿名材料与校赛身份材料分开；历史失败只限定到具体配置，不扩展为模型族或方向无效。

整理前规则原文见[CLAUDE整理前版本](docs/coordination/archive/status/CLAUDE_整理前_20261002.md)，供追溯，不覆盖本启动规则。


当前：rev2已30/30并全量回收；B阶段生产4fit 4/4 VERIFIED、accept双包ACCEPTED、回收1289/1289、账本关闭与关机完成。**2026-10-08 本地完成生产交付登记：F_official 双包交付、V_official 透明后验登记（0.923257/0.912037，结果可见后的候选选择，不能追改旧协议）、N3默认不变。**最新入口为[B阶段交付登记报告](docs/coordination/reports/metric_advancement/达标候选B阶段生产交付与V_official后验登记_20261008.md)、[独立复审](docs/coordination/reports/metric_advancement/rev2全量结果独立复审与候选资格核定_20261007.md)和[生产交付及F1提升计划](docs/coordination/达标候选交付与F1继续提升执行计划_20261007.md)。四份过期交接已归档，旧0/30不再有效。D-Fire C阶段完成，2000张v2语义白名单已发布（JSON SHA3190f0c8…）；旧外部v1及GPU占位接口仍须新版本接入实现，不能据旧准备启动外部训练。账本口径累计约32.38元（其中本轮会话约7.81元）为估算，平台实际账单/无卡/存储未核实；下一需要云主机的节点须先按新付费阶段规则估算并经用户确认，不自行开机。


2026-10-09独立审核补充：读docs/coordination/reports/metric_advancement/达标候选交付执行情况独立审核与补验收_20261009.md与D-Fire近重复闭环与2000语义白名单发布事实报告_20261009.md。旧自动accept覆盖不足，本机追加完整融合/重载/单张列表/仓库外离线包与严格JSON验收通过；旧seal/模型/阈值/登记不追改。847张火焰图带原烟框，必须接入v2，class0不得作正ROI。先本地实现D，再核定新付费范围；不重训已完成矩阵、不自行开机。N3默认不变。

2026-10-09晚D本地完成：读docs/coordination/reports/metric_advancement/R0_外部v2本地实现审核材料_20261009.md（**PENDING_REVIEW，按用户指示待下次汇报审核**）。D0–D7本地v2工程已实现并实测通过：`scripts/external_visual_adaptation_v2_20261009/`（20模块）、`configs/external_visual_adaptation_v2_20261009/protocol.json`、`RUNBOOK_20261009.md`、tests 24项全过、接口电池14/14；本地实测inputs清单`7f8cfff1…`、参考头`60ef16b5…`、外部prepared`9808ef28…`（2000/847/2139/1566）、local verify收据`b3d740b7…`；上传包最终`F:/AI/fire_project/dist/external_visual_adaptation_v2_20261009/package_attempt4/`（tar`4120d927…`，两次空目录电池pass）。旧v1三限制（混合框/单一官方fit schema/GPU占位）已由v2修复并有实测证据。**下一动作需用户三件事：审核R0、确认D/E/F与条件G/H付费范围、开机并提供连接；齐备前不连接云主机、不开机、GPU零计费。** 本地环境有已披露的解释器级偶发不稳定（裸`import sklearn`可复现），未改环境，处置=重跑并记录。

2026-10-09 R0复审修复完成（本段为最新）：独立审核直接修复后 **R0本地工程REVIEW_PASS**（[R0独立审核修复与复验](docs/coordination/reports/metric_advancement/R0_外部v2独立审核修复与复验_20261009.md)；回执`F:/AI/fire_project/reviews/external_v2_r0_review_20261009/attempt1/R0_review_20261009.json`，`paid_execution_authorized=false`、无云端连接/付费/正式训练）。修复后v2为24个Python成员（23模块+1测试）、两份测试44通过1跳过（CUDA待测）、**package_attempt6为空目录电池43通过2排除的唯一执行包**（tar`6edf065b…`；attempt1–5只留证据）。**实测付费范围提案已备好待确认**：[外部v2付费范围核定提案](docs/coordination/reports/metric_advancement/外部v2付费范围核定提案_20261009.md)＋四个range模板（`F:/AI/fire_project/dist/external_visual_adaptation_v2_20261009/paid_scope_proposal_20261009/`，均human_confirmed=false，D+E 2.8h/5.64元、F 3.0h/11.28元、条件G 6.4h/15.04元、条件H 2.4h/5.64元，全含上限20h/37.60元）。**费用包络已确认（2026-10-09，确认记录`paid_scope_proposal_20261009/user_confirmation_20261009.json` `17fe36b6…`）；下一动作需用户：开机并提供连接与平台实际费率（建议先无卡CPU准备再切有卡）——确认前不连接云主机、不开机、GPU零计费、不签seal。** 接手只读巡检独立复验见`F:/AI/fire_project/reviews/external_v2_r0_review_20261009/zcode_takeover_20261009/`（巡检回执`29153b1d…`、电池回执`b2c81369…`）。

2026-10-11 收尾执行完成（本段为最新）：外部v2全链（D→E→F→G→H）已完成并收尾：H生产fit ALL_official1100 VERIFIED（阈值`0.009277916047722101`精确比对、生产包`330d7545…`回收逐件核验）；R4生产交付独立复核已签（`4242aefc…`，**ACCEPT_FOR_DELIVERY**）；300图确认完成（旧0.885542→新0.923567，补充证据、不入1100）；**§4.1 固定31图原平台重放31/31精确相等、输出CSV与H参考SHA完全相同（`5c519381…`）；§4.2 原环境48图E2/E4重放pass=true、2016 logit最大差0.0**（原环境记录可精确复现，跨平台差异如实分别报告）；**完整现场tar闭环`02b41c92…`、179/179成员**；**V_external独立生产候选登记**（JSON `F:/AI/fire_project/reviews/external_v2_r4_review_20261010/wrapup_20261011/V_external_candidate_registration_20261011.json`＋[登记MD](docs/coordination/reports/metric_advancement/V_external独立生产候选登记_20261011.md)；绑R3 `a572fd69…`/R4 `4242aefc…`；1100为来源隔离内部验证、300为D-Fire作者test分区补充证据）；账本session5关闭@2026-10-10T18:47:00Z（终值57.0257元估算非账单；关闭版`f5518442…`已下载）；**云主机已关机**（SSH不可达+AutoDL控制台"已关机"双重验证；抢占式实例重开机可能不可得）。收尾报告：[外部v2收尾执行报告](docs/coordination/reports/metric_advancement/外部v2收尾执行报告_20261011.md)；执行方不自签"全部可信度通过"，N3默认与旧候选不变。看门狗自动化`automation-56d49a0a…`（30分钟/maxRuns=24）。
