# 外部数据源授权通信包（FLAME3 + MIVIA LFDN）— 2026-07-17

> 目的：仅准备通信草稿与跟进日程。**绝不发送任何邮件、绝不注册、绝不下载、绝不写 Cloud 端任何文件**。
> 依据：
> - `docs/research/blind_val_v2_source_evidence_verification_20260716_flame3_independent_audit.md`
> - `docs/research/blind_val_v2_source_evidence_verification_20260716_lfdn_independent_audit.md`
> - `docs/validation/mivia_lfdn_inquiry_letter_drafts_20260716.md`
> - Patch 5 生效表与比赛规则审计
>
> 本文件**不改变**任何来源评级或生效表（不允许写"按本文应改为 X 评级"）。

---

## 1. 给 FLAME3 数据权利方 / 论文作者的英文邮件草稿

> 邮件**草稿**，尚未发送；任何占位符 `{{...}}` 都必须在发送前由用户替换为实际值。

**Subject (English):** Inquiry regarding FLAME3 dataset usage for an internal, non-public computer-vision competition research

**Body (English):**

```
Dear {{PRIMARY_CONTACT}} / FLAME3 Data Rights Team,

My name is {{TEAM_LEAD_NAME}}, representing {{TEAM_NAME}}, a small research group
participating in {{COMPETITION_NAME}} — an internal, non-public computer-vision
competition focused on flame / fire / smoke detection in image and video data.

We have been studying your work and the FLAME3 dataset (paper:
"FLAME3: A Large-Scale Annotated Dataset for Flame Detection"), and we would
like to respectfully request clarification on a few usage questions before we
proceed with any further evaluation work that depends on FLAME3.

The intent of this inquiry is strictly limited to **non-public internal
competition research**. We are not requesting public release of the dataset,
and we are not seeking any kind of redistribution right. Our five concrete
questions are listed below.

1. **Subset availability.** Could you kindly indicate how we may obtain
   access to the FLAME3 RGB CV Subset, and/or to the full FLAME3 dataset,
   for the limited purpose described above? If a formal application form,
   institutional agreement, or signed terms-of-use is required, please
   let us know the standard procedure and the typical review timeline.

2. **Internal model evaluation license.** Would the rights holders allow us
   to run our internally-trained detection models (under active development
   during the competition) on the FLAME3 images, strictly for offline
   evaluation (i.e. no live deployment, no public exposure)? Please clarify
   whether such evaluation requires any additional license or addendum.

3. **Retention of private evaluation samples.** If we are granted access,
   would it be acceptable for us to retain a small, fixed evaluation subset
   on our own internal storage (encrypted, access-restricted, located on
   {{CLOUD_VM_LOCATION}}) for the duration of the competition and a short
   post-competition archival period? We will not redistribute any retained
   images.

4. **Publication of aggregated metrics.** Would the rights holders allow us
   to publish **aggregated evaluation metrics** (for example: precision,
   recall, F1, confusion-matrix summaries, per-category counts) referencing
   the FLAME3 subset, in competition-related internal reports and, if
   applicable, in a post-competition technical write-up? We would of course
   cite the FLAME3 paper and dataset version in the standard academic way.
   We would also ask whether, and under what conditions, releasing model
   weights that have been evaluated on FLAME3 would be acceptable (for
   example: weights only, no FLAME3 images inside the artifact).

5. **No redistribution of raw images.** To be explicit: we are **not**
   requesting any right to redistribute the original FLAME3 images or
   annotations. We are also not requesting any change to the existing
   FLAME3 license terms.

If any of the above questions fall outside what you are able to answer by
email, please direct us to the appropriate formal channel (institutional
agreement, data-access committee, etc.) and we will follow your standard
procedure.

For context that may help routing the request:
  - Competition name:    {{COMPETITION_NAME}}
  - Team name:           {{TEAM_NAME}}
  - Team lead:           {{TEAM_LEAD_NAME}}, {{TEAM_LEAD_EMAIL}}
  - Intended start date: {{START_DATE}}
  - Expected deadline:   {{EXPECTED_DEADLINE}}
  - Working location:    {{CLOUD_VM_LOCATION}} (private research VM)

We would be very grateful for any guidance you can share, even if the
answer is simply "this is not possible at the moment" — that would already
help us plan the rest of our evaluation pipeline accordingly.

Thank you very much for your time and for your contribution to the
research community through the FLAME3 dataset.

Kind regards,
{{TEAM_LEAD_NAME}}
{{TEAM_LEAD_EMAIL}}
on behalf of {{TEAM_NAME}} / {{COMPETITION_NAME}}
```

---

## 2. MIVIA LFDN 跟进日程（已发送首封邮件，**不重复发送**）

### 2.1 已发送首封邮件 — 仅引用、**不再起草或发送**

- 首封邮件原文与背景：见 `docs/validation/mivia_lfdn_inquiry_letter_drafts_20260716.md`
- 本通信包**不复制、也不改写**该邮件正文，仅引用其存在性与日期。
- 不允许在未收到答复前再次发送同一邮件的"新版"或"加强版"——这会被视为骚扰通信，且会污染 Patch 5/6 的来源评级。

### 2.2 跟进里程碑

| 里程碑 | 相对首封邮件 | 触发动作 | 状态标签 | 备注 |
|---|---|---|---|---|
| M0 | 第 0 天 | 已发送首封邮件（2026-07-16） | `outreach_pending` | 引用 `mivia_lfdn_inquiry_letter_drafts_20260716.md` |
| M1 | 第 7 天 | 礼貌跟进邮件（见 2.3） | `followup_d7_sent` | 仅在 0 答复时才发 |
| M2 | 第 14 天 | 标注"外部响应阻塞" | `external_blocked` | 触发切换策略清单（见 2.4） |
| M3 | 第 21 天 | 升级到备用联系人（若已知） | `escalated_backup` | 仅在 2.4 切换策略已记录后 |

### 2.3 第 7 天礼貌跟进邮件草稿（英文，短）

```
Subject: Gentle follow-up: MIVIA LFDN dataset inquiry (sent {{FIRST_EMAIL_DATE}})

Dear {{PRIMARY_CONTACT}},

I am writing to follow up on my previous email of {{FIRST_EMAIL_DATE}}
regarding the MIVIA LFDN dataset. I understand that requests of this kind
often require internal review, and I am not in a rush.

If a quick acknowledgement ("received, under review") would be possible,
it would already help us plan our internal evaluation timeline.

If a substantive response is not feasible at the moment, simply letting
us know that the inquiry is on hold would also be very helpful, so we
can adjust our pipeline accordingly.

Thank you again for your time.

Best regards,
{{TEAM_LEAD_NAME}}
{{TEAM_LEAD_EMAIL}}
{{TEAM_NAME}} / {{COMPETITION_NAME}}
```

### 2.4 第 14 天"外部响应阻塞"切换策略清单

当 MIVIA LFDN 进入 `external_blocked` 状态时，按以下顺序评估切换（**不**自动执行，仅记录候选动作）：

1. **仅用 LFDN 已确认的子集**：在 MIVIA 公开网页 / 已发表论文中已经列出、且不依赖实时许可即可引用的样本清单范围内使用 LFDN 引用；不引入任何"待授权"样本。
2. **若 Patch 5 评估仍依赖 MIVIA 实时许可**：
   - 将 MIVIA LFDN 从 **Patch 6 主路径**剔除；
   - 改用替代源（详见 Patch 6 候选表 / 各 `_independent_audit.md`）；
   - 在 `docs/validation/blind_eval_records.md` 中记录"已切源"事实，并在下一份周报中标注。
3. **保留 MIVIA 询问记录**：不删除已发邮件与答复追踪，但所有产物中标注"许可未到位"。

---

## 3. Patch 6 准入核对清单（按来源）

> 收到何种书面答复后方可进入 Patch 6 审计？

### 3.1 FLAME3

| # | 必要书面答复条件 | 当前是否满足 |
|---|---|---|
| F1 | 数据权利方（或其正式委托代理）的**明示书面许可**，含邮件或 PDF 签字件 | 否 |
| F2 | **可分发的子集清单**（哪些文件/帧/标注可被本团队访问） | 否 |
| F3 | **保留私有评估样本**的明确确认（数量、时长、存储位置） | 否 |
| F4 | **聚合指标发布范围**（精度/召回/F1/混淆矩阵；模型权重可否发布） | 否 |
| F5 | **不要求重分发原图**的承诺已写入授权函 | 否（默认满足，但应明文写入） |

### 3.2 MIVIA LFDN

| # | 必要书面答复条件 | 当前是否满足 |
|---|---|---|
| M1 | 数据权利方的**明示书面许可** | 否 |
| M2 | **可分发的子集清单** | 否 |
| M3 | **保留私有评估样本**的确认 | 否 |
| M4 | **聚合指标发布范围** | 否 |
| M5 | **不要求重分发原图**的明文承诺 | 否（默认满足，但应明文写入） |

> 任何来源在以上四项（明示许可 + 子集清单 + 保留确认 + 发布范围）中任一项缺失时，**不得**进入 Patch 6 审计。

---

## 4. 用户发送前应替换的占位字段清单

发送前必须替换以下占位符为实际值。建议在替换前先完成内部审批。

### 4.1 必填占位符

| 占位符 | 含义 | 如何获取 |
|---|---|---|
| `{{TEAM_NAME}}` | 团队名称 | 内部比赛报名表 |
| `{{COMPETITION_NAME}}` | 比赛名称 | 内部比赛通知 / 主办方 |
| `{{PRIMARY_CONTACT}}` | 第一收件人姓名 | FLAME3 论文通讯作者 / MIVIA 实验室主页 |
| `{{TEAM_LEAD_NAME}}` | 团队负责人姓名 | 内部确认 |
| `{{TEAM_LEAD_EMAIL}}` | 团队负责人邮箱 | 内部邮箱；建议使用比赛专用邮箱 |
| `{{START_DATE}}` | 计划开始日期 | 内部项目排期 |
| `{{EXPECTED_DEADLINE}}` | 期望截止日期 | 比赛规则 |

### 4.2 可选占位符

| 占位符 | 含义 | 何时填写 |
|---|---|---|
| `{{CLOUD_VM_LOCATION}}` | 云盒 / VM 描述（如 `F:/AI/fire_project/`） | 若涉及云盒使用，则必须明文写出位置；如不涉及，可改为 "local encrypted workstation" |
| `{{FIRST_EMAIL_DATE}}` | 首封邮件实际发送日期 | 仅在 MIVIA 第 7 天跟进邮件中使用 |

### 4.3 发送前 checklist（用户自检）

- [ ] 已替换所有 `{{...}}` 占位符
- [ ] 邮件末尾署名与正文一致（团队、比赛、联系人、邮箱）
- [ ] 云盒 / VM 描述已脱敏（不写入 SSH 地址 / 凭据）
- [ ] 已确认不会附上任何盲集图片作为"示例"
- [ ] 已将本邮件归档到 `docs/validation/external_correspondence/`（**仅占位**，实际归档由用户决定）

---

## 5. 禁止承诺（明确列出）

本邮件 / 跟进流程**不得**承诺以下任何一项：

1. **公开数据** — 不得承诺会公开发布 FLAME3 / MIVIA 的原始图片或标注。
2. **再分发数据** — 不得承诺会向任何第三方（包括队友以外的人、未来的开源仓库、未来的论文补充材料）再分发原始数据。
3. **已获得许可** — 在收到 §3 答复之前，事实不成立；**不得**在任何材料中写"已获得许可"或类似措辞。
4. **任何商业使用** — 不得承诺将 FLAME3 / MIVIA 数据用于商业产品、SaaS、付费模型。
5. **对原作者论文的署名影响** — 不得暗示本次通信会影响原作者论文的署名、致谢或合作安排。

> 违反以上任一条都会污染 Patch 5 / Patch 6 评级，并在 `docs/validation/blind_eval_records.md` 中作为"承诺越界"事件被记录。

---

## 6. 提交后动作（本文件生成后）

- 本文件**不** git 暂存、不提交。
- 实际发送动作由用户在审阅本文件后**离线**完成。
- 发送后，用户应：
  1. 将发送成功的邮件归档到内部存档目录；
  2. 在 `docs/log/YYYY-MM-DD.md` 工作日志中追加一行（不修改旧行）记录"已发送 FLAME3 / MIVIA 询问"；
  3. 等待对方答复；未收到答复前不得变更 Patch 5 / Patch 6 任何评级。
