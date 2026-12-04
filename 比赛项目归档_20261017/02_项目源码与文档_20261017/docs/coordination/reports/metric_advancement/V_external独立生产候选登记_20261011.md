# V_external 独立生产候选登记

日期：2026-10-11。执行方：原执行agent（按[R4生产交付独立复核](R4_外部v2生产交付独立复核_20261011.md)与[R4通过后执行agent收尾指示](../../guides/R4通过后执行agent收尾指示_20261011.md)登记；**执行方不自签审核结论**）。

**登记对象：纯视觉 `V_external`（不是融合 `F_external`）。** 机器可读登记JSON：`F:/AI/fire_project/reviews/external_v2_r4_review_20261010/wrapup_20261011/V_external_candidate_registration_20261011.json`。

## 绑定签署件

| 文件 | SHA256 |
|---|---|
| R3 签署件（REVIEW_PASS，仅V_external进入条件H） | `a572fd693d7ff1426a02640c8400ef218374283e95682857669d4e436fea30c9` |
| R4 签署件（ACCEPT_FOR_DELIVERY） | `4242aefc94a0166e2a2286918f79463ba4a3854ef0ca2325bc0881262d3644c6` |
| 补充复核回执 `supplement_review_20261011.json`（原平台推理与回收补核，SUPPLEMENT_REVIEW_PASS） | `7678b86f06c43af295c5670d05755e3c6f157d0c37cae2160218a44508e2fb7d` |

## 身份（固定值，本机逐件实测）

| 字段 | 值 |
|---|---|
| 逻辑pack SHA256 | `967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207` |
| 原manifest SHA256 | `60d1fd568a581e83bc0fd79a123c86ab3b30e16aa6b37645c59ad067016c7622` |
| checkpoint SHA256（last.pt） | `4673f828deeab61f3467d95b78d5b14b46f274399b37b0c303950d5a0b7142dc` |
| 无缓存transport SHA256 | `dcc36258b4f13b0c8cbf67ac9da504934488ff87e0d358c6aa38db405032c926` |
| 无缓存transport大小/成员 | 745,963,520字节；41个manifest成员及manifest本身，共42文件 |
| 冻结生产阈值 | `0.009277916047722101`（判正 `score >= threshold`） |
| R3全1100内部验证 | F1=`0.9347198151357596`、Recall=`0.9363425925925926`；TP809/FP58/FN55/TN178 |

推荐交付件：[V_external_clean_delivery_20261011.tar](F:/AI/fire_project/reviews/external_v2_r4_review_20261010/independent_attempt1_20261011/V_external_clean_delivery_20261011.tar)（本机实测SHA与大小与上表一致）。

口径说明：原transport实际含16个未列入manifest的`.pyc`字节码缓存（已实测核实）；推荐交付包为从核验原件重建的**源文件包**（不复制缓存，原件保留）。缓存字节码跨Python补丁版本的比较未通过，**不记为通过、也不解释为模型被篡改**。原包、原seal、checkpoint、manifest、代码与阈值均保持原字节未改；包内原有`PENDING_R4`不追改，以R4签署件与本登记表明交付已通过。N3默认入口与旧候选保留不变。

## 结果口径与补充证据

- 1100图成绩为**来源隔离内部验证**，不是官方成绩；正式测试入口选择另行核定，本登记不切换默认。
- 300图确认为D-Fire作者test分区固定确认（旧V_official F1 0.885542→新V_external 0.923567，净减14错误、其中净减16误报/净增2漏报），**另列补充证据**，不与1100结果合并、不参与生产阈值选择。
- 平台补核（2026-10-11）：31图原平台重放**逐字节精确复现**（输出CSV与H参考SHA完全相同`5c519381…`、0标签变化）；48图E2/E4原环境重放**2016 logit最大差0.0**。回执见 `F:/AI/fire_project/reviews/external_v2_r4_review_20261010/wrapup_20261011/`。
- 跨平台（Windows/RTX4060）数值差异仍如实披露（31图6张分数差≤7.6e-5；823图曾1标签变化），与原环境精确复现分别报告；执行方不自签"全部可信度通过"。
