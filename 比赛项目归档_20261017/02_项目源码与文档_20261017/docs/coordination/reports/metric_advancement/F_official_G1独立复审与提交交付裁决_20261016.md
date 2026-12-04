# F_official G1独立复审与提交交付裁决

日期：2026-10-16，北京时间。指定复核者：Codex R。审阅[执行材料](F_official_正式评分执行与G1交回_20261016.md)、[G0正式放行](F_official_CPU修订独立复审修复与G0正式放行_20261016.md)及原始产物；两名子agent分别独立核验身份和逐图算术，R本人重跑原独立checker、严格JSON电池及CPU模型包闭环。

**裁决：`ACCEPT_FOR_SUBMISSION`，建议有可用次数时将这份固定F作为下一份提交。实际G1已签，最终CPU交付已完成；不需要再运行GPU或package。** 本结论确认工程与交付有效，不能确认F的官方分数，更不能承诺超过AND的0.5973。

## 1. 可直接上传的文件

[F_official_20261016.json](F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt3_Rfix_20261016/delivery/submission_ready_20261016/F_official_20261016.json)

```text
SHA256 4240f35aa0f2824dea1d0ac8c727d75afc8cd78f397b1624eb96c5fb1eef40c1
5313张：有火1251，无火4062
```

实际签署件：[G1_F_official_20261016.json](F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt3_Rfix_20261016/acceptance/G1_F_official_20261016.json)，SHA `e15fc2a72e2703970d850a7ab875609fba9ab347d2e7b134fcb9c71585d90e55`。原unsigned草案`a5a6f995…`未改；真实签署验证器正例通过，错scope、非独立复核者、错JSON SHA、错验收身份四类负例全部拒绝；最终签署落盘后再验证通过。

CPU最终交付目录另有`delivery_manifest_20261016.json`、`README_20261016.md`和`SHA256SUMS`。manifest文件SHA `214d122a05407667b5f8680f171842c2a94e09954894e80577096ba1f5bb3806`；最终14项闭环全过，状态`READY_FOR_USER_UPLOAD`。上传平台只选上述JSON，用户手动完成；其他文件用于复现和核对。

## 2. 独立验收结论

| 核验层 | 实测结论 |
|---|---|
| 完全独立标准库复算 | 85,743项通过；33原始CSV、15,939条seed评分、5313张实际图片SHA、全部融合字段和标签一致，最大浮点差0.0、标签差0 |
| 身份与工件闭环 | 基础27,496项及模型/worker补核181项通过；33片state/receipt/spec/log/原始CSV、23源码、原包28成员、三权重、成员及G0一致 |
| 原独立checker由R重跑 | pass=true，1251正、0标签差，另存R目录，不覆盖执行方回执 |
| R交付与签署核验 | 26项CPU审计通过；严格JSON8负例及1正例通过，原包成员再哈希、prepare副本及SHA清单一致；G1真实验证器通过 |
| 最终CPU交付 | R已运行一次最终package；14项独立闭环通过，JSON与接受原件逐字节相同，G1/manifest/三份文件SHA清单闭合 |

阈值仍为`0.15372359783699113`，公式严格为原始Python `sum([s21,s22,s23])/3.0`，再与未舍入`old_visual_score`相加除2，以`>=`判正。未使用N3权重、未增加阈值或融合权重，未重跑视觉模型。

原完整F模型包逻辑SHA仍为`4cf9928920a3ceac06c7bba13d918caa2b2e63c248fb9b0d750fee26d1e09bf1`，28成员字节不变。任意新图片按交付manifest中的原完整F入口离线推理；本次5313分数CSV只是加速复用资产，不能冒充模型文件。

## 3. 必须披露的效果判断

| 对照 | 原判火数 | 与F标签不同 | F新增判火 | F减少判火 |
|---|---:|---:|---:|---:|
| C1 | 1831 | 580 | 0 | 580 |
| V_external | 1825 | 632 | 29 | 603 |
| V_official | 1530 | 279 | 0 | 279 |
| V_AND（当前官方最高0.5973） | 1424 | 231 | 29 | 202 |

F没有与已提交结果重复，属于已冻结的另一份候选。相对AND净少判火173张，但净减少的是误报还是正确检出，目前没有测试真值可确定；仍可能提高精确率同时损失召回。因此建议尝试一次，不把“少报”当成必然提分，也不对这231张作人工改判。

**检测响应很弱，不能宣传本次已证明检测互补有效。** 三个YN在5313张上的非零评分仅2、0、5张，最大分数分别为0.0012357702944427729、0、0.739195704460144。独立CPU读取三份checkpoint均为`names={0:'fire'}`、`nc=1`；真实worker加载正确三权重，参数及批次返回数完整，未发现漏记录填0或错类别映射。该现象是真实输出；其原因及泛化能力不是本次工程验收能够证明的。

进一步复算显示：**这5313张上的最终F标签，与仅用`old_visual_score/2`按原F阈值比较的结果逐图相同。** 这是对已冻结输出的事后描述，不建立新候选或替换生产公式；F实际表现更接近严格的视觉筛选，不能称检测模型补出了新火。

草案筛除公式给出1.017282…，规范上应写`min(1,公式上界)=1.0`；该上界没有筛除作用，更不是成绩或收益预测。实际G1已增加截断与说明，原草案保留。此前由官方显示F1推导的P上界仍以完整5313、标准正类F1和实际上传映射一致为条件；本审核未从这些反馈反选新阈值。

## 4. 环境及报告勘误处理

接受代码页936→65001的启动上下文修复。原attempt2/3只因Windows版本报告不同被拒，底层版本及模型相关依赖未变；实验与本机stdlib的`ver`解析/回退逻辑一致，attempt4实时环境检查走`live==recorded`精确相等分支。没有改封存源码、环境记录、推理参数或放宽门槛，失败回执保留。G0批准的源码release仍为`9bc6cbcf…`。

执行材料§7声明“根=attempt3”，但`_revision_selftest_20261016`实际位于其父目录`F_official/`，链脚本及transcript完整SHA均匹配；属路径说明遗漏，不是缺证据。后续引用使用实际父目录。

复核过程中两个独立辅助脚本各有一次探针误报：tuple与JSON list比较、静态字符串探针与合法源码拼写不符。修正独立检查器后全过，首版失败回执保留；未改任何产品代码、模型、正式评分或标签。

## 5. 物证与后续动作

审核根：`F:/AI/fire_project/reviews/f_official_g1_review_20261016/`。

| 物证 | SHA256 |
|---|---|
| `identity_20261016/identity_audit_receipt_20261016.json` | `a6ae4e04583b700560e3637548946da6df4677e50dda7f159a02e89dfecc3164` |
| `identity_20261016/worker_class_audit_receipt_rev1_20261016.json` | `790048ed25abf2c54eaaacccf7552aa2adcbaaedd9c6502988257c98ee6862c4` |
| `recompute_20261016/independent_recompute_R_20261016.json` | `699a01a507ee27b074f580126337f5f5ba2b987ba900d91bdf3664e71faf900d` |
| `root_20261016/root_delivery_audit_20261016.json` | `ccf0d8fb537af93b8d489e5f089487bcf4610d9eaab74131c30af513d90351a4` |
| `root_20261016/G1_signed_validation_20261016.json` | `0f06826d1eaa63b03a6e6f53b12685a67490cdcbf35193ec635085c69e0bcc1a` |
| `root_20261016/final_delivery_closure_20261016.json` | `956fe460d97445f2e2e902460f7ff91e17e86027bc70c23a8281d141d34153c9` |

**给执行agent：本范围已由R签G1并完成最终CPU组包，不再执行package、不重跑评分或GPU电池；保留全部现场。** 用户有可用提交次数时可手动上传§1的精确JSON，取得反馈后记录原始显示分数/时间/上传文件SHA。当前最高AND0.5973保持有效；F正式成绩尚未获得。

本次复核及最终组包未GPU前向、未训练、未连接云端或产生新租机费用、未上传比赛平台，N3默认及所有旧冻结资产未改。

项目当前状态与文档索引已同步。交付链接检查：2257份文件、471个链接，`errors=[]`、退出码0。
