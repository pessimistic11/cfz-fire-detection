# MIVIA / LFDN 询问信草稿（D3 — 仅起草，未发送）

> 起草日期: 2026-07-16
> 起草者: Patch 5 决策主编排 agent
> **状态: 仅草稿，未经您签字。不得发送 — 待您逐条复核 + 填入真实联系人 + 决定是否发送时机与渠道**

---

## 0. 草稿级纪律声明

**这两份询问信**只草拟由您审阅后再决定的文本，**不**经任何邮件、IM、表单渠道发送；未粘贴、未替换占位符、未签署。

**询问的边界**：仅获取**许可范围的书面确认**。不询问数据下载链接本身（MIVIA / LFDN 申请页本身已提供下载渠道）；不询问训练参数；不询问模型权重分享；不写"请免费授权"等表达。

**回信模板**：附件 1（MIVIA 版本）适用于 mivia@unisa.it / asaggese@unisa.it；附件 2（LFDN 版本）适用于 MIVIA Lab 联系邮箱。两者**独立**信件，**不**合并（因 LFDN 与 MIVIA 31 视频同机构但不同数据集，license 与 contact 路径可能不同）。

---

## 附件 1 — MIVIA Fire Detection Dataset 询问信（草案，未发）

**收件人候选**：`asaggese@unisa.it`（Alessia Saggese, MIVIA lab 维护者，参考 [mivia.unisa.it](https://mivia.unisa.it/datasets/video-analysis-datasets/fire-detection-dataset/) Help 邮箱）；`mivia@unisa.it`（实验室一般联系邮箱）
**Cc 候选**：P. Foggia / M. Vento 教授（cc 仅作礼貌性告知，不并联索要）
**Subject**（草稿，待您修改）: `MIVIA Fire Detection Dataset — licensing enquiry for academic competition blind validation (SF-2026-01)`

---

**邮件正文**（草案）：

> Dear Prof. Saggese,
>
> I am writing on behalf of an undergraduate team participating in the "China Mobile Cup — 2nd Zhejiang Province University AI Competition" (competition ID: SF-2026-01; task: binary fire/non-fire image classification; final ranking metric: F1). We are building an internal-only blind validation set for our candidate model evaluation. **We would greatly appreciate your guidance on the licensing terms for the MIVIA Fire Detection Dataset** before any concrete action.
>
> Our planned use is **strictly internal**: blind evaluation of trained model candidates on held-out frames extracted from the 31 videos, with no public dataset publication. Specifically we would like written confirmation on the following seven points:
>
> 1. **Acquisition path.** Will the current `https://mivia.unisa.it/datasets-request/` workflow (register → select dataset → receive download link) remain the supported path, or has the `register` page moved to the current WordPress user system? We ask because we observed `register` returning HTTP 404 on 2026-07-16.
>
> 2. **Training and internal evaluation license.** May we use the 31 videos, after sampling frames at e.g. one frame per 30 frames, as an *internal* binary fire/non-fire classification evaluation pool, with the videos never redistributed or made publicly downloadable?
>
> 3. **Frame sampling and per-frame label licensing.** The dataset provides only video-level fire/no-fire labels, not per-frame flame bounding boxes. If we manually re-annotate each sampled frame with our own flame labels (without revealing MIVIA's video-level labels or the original video files themselves), does this constitute a derivative work under the "research-only, please cite" convention, or does it require separate written permission?
>
> 4. **Private lockbox usage.** If we reserve a subset of the sampled frames for a private "lockbox" pool not used for training and never publicly released, does this remain within the conventional use?
>
> 5. **Redistribution restrictions.** May we (a) cite the dataset in our internal technical documentation, and (b) report F1 numbers on MIVIA-derived frames in our final defense slides, **without** sharing the frames themselves or our per-frame labels outside the team?
>
> 6. **Commercial or competition submission boundary.** Our competition submission format is a JSON file `{image_name.jpg: 0_or_1}` uploaded to the platform; no image or label data leaves our internal evaluation environment. Is this compatible with the "research-only" convention, or does the platform-mediated submission cross a boundary?
>
> 7. **Source clearance of the underlying videos.** Your dataset page states the 31 videos were "acquired in real environments and downloaded from the web" with a reference link to Bilkent VisiFire. Could you confirm that MIVIA holds or has cleared the underlying rights for all 31 videos under the conventional research use, so that no third-party copyright claim (e.g. YouTube / news outlets) attaches to any of the 14 fire videos or 17 non-fire videos?
>
> We will of course cite Foggia, Saggese, Vento (IEEE TCSVT 2015, DOI 10.1109/tcsvt.2015.2392531) and any other reference you recommend. We are happy to provide further clarification on our evaluation methodology or to sign any standard agreement you require.
>
> Thank you very much for your time and guidance.
>
> Best regards,
> Lèguān Chen (陈乐观)
> Hangzhou Dianzi University, China
> Undergraduate team member, SF-2026-01 fire-recognition competition
> 24061229@hdu.edu.cn

---

**附注（用户复核时关注）**：

- 询问 1 反映项目实际观察到的 `/register` 404 — 措辞中性，不指责；
- 询问 2-6 全是**许可范围**询问，不请求下载链接（下载链接走 datasets-request 渠道）；
- 询问 7 是 fire 视频 "downloaded from the web" 部分的关键 — 必须弄清是否每一帧都清权；
- 全文不使用 "授权" 或 "免费" 字样 — 用 "guidance on licensing terms" 与 "written confirmation"；

---

## 附件 2 — LFDN (Large Fire Dataset improved with Negative samples) 询问信（草案，未发）

> **重要：LFDN 与 MIVIA 31 视频同机构（MIVIA lab, University of Salerno），但申请渠道是否共用尚未一手确认**。在发送本信前请先验证 LFDN 当前申请入口；本信假设仍走 MIVIA lab 联系邮箱（需用户复核路径）。

**收件人候选**：`mivia@unisa.it`（实验室一般联系邮箱；附注一笔标注 LFDN + Gragnaniello 2024 引用，以便收件人识别）；`agragnaniello@unisa.it`（如 Antonio Gragnaniello 有 UNISA 邮箱可作直接联系）；或在 `https://mivia.unisa.it/large-fire-dataset-with-negative-samples-lfdn/` 后续维护出 contact 字段时改用彼处
- 姓名: Lèguān Chen (陈乐观)
- 机构与角色: Hangzhou Dianzi University, China（火情识别竞赛 SF-2026-01 团队成员，本科生）
- 联系邮箱: 24061229@hdu.edu.cn

---

**邮件正文**（草案）：

> Dear MIVIA Lab team,
>
> I am writing on behalf of an undergraduate team participating in the "China Mobile Cup — 2nd Zhejiang Province University AI Competition" (competition ID: SF-2026-01; task: binary fire/non-fire image classification; final ranking metric: F1). We are evaluating the **Large Fire Dataset improved with Negative samples (LFDN)** announced 2024-05-07 by Gragnaniello, Greco, Sansone, Vento for inclusion as a source in our internal blind validation pool, and would appreciate your guidance on the licensing terms before any concrete action.
>
> Our planned use is **strictly internal**: blind evaluation of trained model candidates on a sampled subset of the 36,554 images with the original bounding box labels treated as ground truth, with no public dataset publication. Specifically we would like written confirmation on the following seven points:
>
> 1. **Acquisition path.** What is the current download / application workflow for LFDN? Is it identical to the MIVIA Fire Detection Dataset workflow at `https://mivia.unisa.it/datasets-request/`, or does LFDN have a separate request page? The LFDN dataset page currently does not list a separate contact path.
>
> 2. **Training and internal evaluation license.** May we use LFDN images and their bounding box labels, after stratified sampling to roughly 1,500–3,000 images, as an *internal* binary fire/non-fire classification evaluation pool, with the original images never redistributed and the bounding box labels treated as authoritative per-image flame ground truth?
>
> 3. **Bounding box use.** The bounding boxes appear to be the primary annotation. May we use them directly as our internal flame-region references without re-annotation, given that our task is per-image binary classification (not detection)?
>
> 4. **Private lockbox usage.** If we reserve a subset of LFDN images for a private "lockbox" pool not used for training and never publicly released, does this remain within the conventional use?
>
> 5. **Redistribution restrictions.** May we (a) cite LFDN in our internal technical documentation, and (b) report F1 numbers on LFDN images in our final defense slides, **without** sharing the images, the bounding box labels, or our sampled subset outside the team?
>
> 6. **Commercial or competition submission boundary.** Our competition submission format is a JSON file `{image_name.jpg: 0_or_1}` uploaded to the platform; no LFDN image, label, or our subset leaves our internal evaluation environment. Is this compatible with the convention associated with LFDN, or does the platform-mediated submission cross a boundary?
>
> 7. **Source clearance and overlap with the MIVIA Fire Detection Dataset.** LFDN is published by the same lab as the 31-video MIVIA Fire Detection Dataset. Could you clarify the relationship between the two: are LFDN images extracted from the same 31 videos, from additional video sources beyond the 31, or from independent footage? This clarification is necessary for our internal overlap audit (SHA-256 + perceptual hash) and for the family grouping we intend to apply for blind-validation independence.
>
> We will of course cite Gragnaniello, Greco, Sansone, Vento (2024) "Fire detection in videos combining a deep neural network with a model-based motion analysis" (submitted to Neural Computing and Applications) and any other reference you recommend. We are happy to provide further clarification on our evaluation methodology or to sign any standard agreement you require.
>
> Thank you very much for your time and guidance.
>
> Best regards,
> Lèguān Chen (陈乐观)
> Hangzhou Dianzi University, China
> Undergraduate team member, SF-2026-01 fire-recognition competition
> 24061229@hdu.edu.cn

---

**附注（用户复核时关注）**：

- 询问 1 反映本轮 LFDN 主页**无单独申请渠道**的观察 — 与 MIVIA 31 视频的关系要先厘清；
- 询问 7 是 LFDN 与 MIVIA 31 视频**重叠风险**的关键 — Gragnaniello 2024 论文摘要说 "model-based motion analysis" 是否暗示 LFDN 图像主要来自 MIVIA 同批视频？若如此则家族完全相同，不可同时用于 dev + lockbox；
- LFDN **含 bbox 标注**是与 MIVIA 31 视频最大差异点 — 但**不能**因此假设 LFDN 必含 frame-level flame ground truth（bbox 是局部框，不是视频级 fire/no-fire）；
- 全文不使用 "授权" 或 "免费" 字样 — 与 MIVIA 信风格一致。

---

## 用户发送前的最终核查清单

| 步骤 | 动作 | 状态 |
|---|---|---|
| 1 | 验证附件 1 收件人邮箱仍在用（`asaggese@unisa.it` / `mivia@unisa.it`）；cc 是否需要？ | ⏳ 待您 |
| 2 | 验证附件 2 收件人邮箱是否合适（LFDN 与 MIVIA 申请可能共用，但需先确认） | ⏳ 待您 |
| 3 | 邮件签名 / 姓名 / 机构 / 邮箱是否填入实际内容（已按全英文 + 24061229@hdu.edu.cn 替换，附件 1 L54-56 / 附件 2 L109-111） | ⏳ 待您 |
| 4 | 是否要在询问 7 加更尖锐的"MIVIA 是否包含在 LFDN 内"或"MIVIA 与 LFDN 是否完全互斥"措辞？ | ⏳ 待您 |
| 5 | 是否将本信抄送您本人？ | ⏳ 待您 |
| 6 | 发送时机：是否等 Patch 5 决策用户审批完毕后再发？ | ⏳ 待您 |
| 7 | 是否要在询问中加入 "我们也接受 phone / video call 短期沟通" 表达？ | ⏳ 待您 |
| 8 | 是否保留 `Please cite` 引用条款作为正式约束，还是仅作礼貌性的复述？ | ⏳ 待您 |

---

## 本草稿的合规自检

| 检查项 | 状态 |
|---|---|
| 未发送 | ✅ 仅落盘到草稿文档，无邮件触发 |
| 未含 D-Fire / Kaggle 镜像 / 任何商业平台的提及 | ✅ |
| 未含云主机凭据 / 私钥 / 令牌 | ✅ |
| 未要求 MIVIA / LFDN lab 提供下载链接本身（走官方申请渠道） | ✅ |
| 未含 "授权" / "免费" 等敏感措辞 | ✅ |
| 未承诺回信期限或具体下载数量 | ✅ |
| LFDN 与 MIVIA 询问已分开为两份独立信 | ✅ |
| 询问七项完整：获取方式 / 训练内部评测 / 抽帧派生标签 / lockbox 使用 / 再分发 / 商业竞赛 / 原始来源清权 | ✅ |

---

> 本草稿存放在 `docs/validation/mivia_lfdn_inquiry_letter_drafts_20260716.md`，**未经您签字**前**不得**发送。
