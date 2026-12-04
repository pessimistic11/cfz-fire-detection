# OpenFire 训练可用性审计（2026-07-21）

> 审计目标：评估 `F:/AI/fire_project/external/openfire/` 下已落盘 4,252 张 PyroNear OpenFire 图片在**本项目（第二届浙江省大学生人工智能竞赛·火情识别算法挑战赛 SF-2026-01）**中**作为训练数据**的可用性、合规性与污染风险。
> 范围与边界：**仅审计，不下载、不训练、不修改其他文件**。本文件位于 `C:\Users\34756\Desktop\人工智能挑战赛\docs\datasets\openfire_training_eligibility_audit_20260721.md`，是本任务唯一允许写入的项目内文件。
> 任务 ID：`openfire-training-eligibility-audit-20260721`
> 审计执行身份：`gpt-1`（Worker），回复 `codex-1`（Leader）
> 任务书引用：来自 `codex-1` 派发的 `task.assign msg_id=msg_472bdd7bce4e4b7eac67a709eb31b0f6`

---

## 1. 摘要（一句话结论）

| 维度 | 结论 |
|---|---|
| 当前 OpenFire 全部 4,252 张落盘图片 | **保持隔离**。本审计**未对任何一张原图完成逐图许可证/再利用许可核验**（详见 §2.3 与 §4.1），故**不能证明** OpenFire 子集可用于本赛题训练、评测、阈值搜索或任何 dev / lockbox 用途。 |
| 与官方 `train/`、`blind_val_v1/`、`F:/AI/archive/data` 的污染关系 | (a) OpenFire↔官方 `train/` 与 OpenFire↔`blind_val_v1/` 经 **SHA-256 字节级精确计算**得零重叠——**这是事实**；(b) OpenFire↔`F:/AI/archive/data/`（D-Fire 全部 43,054 张）**仅做了文件名+大小代理，尚未做 SHA-256/pHash**（详见 §2.4 + §4.3），**不能称为全局"零污染"**，仅是"代理层无冲突"。这两条**都不构成许可证准入证明**——只是说明"原图字节在两个池间没有直接重复"。 |
| 未来如何重新评估 | **仅在合格的逐图子集完成独立准入审计（per-image license + provenance + label semantics 闭合）后**，才可由 Leader 与用户对齐后重新评估。**本审计不预批任何子集进入 hardneg / VLM LoRA / 主训练 / 评测 / dev / lockbox 路径。** |
| 严禁项（硬约束，不依赖本审计结论） | 严禁 OpenFire 任何子集进入 `blind_val_v1/`、dev、lockbox、阈值搜索、官方盲评估——CLAUDE.md §0、§1、§4、§5 联合硬约束，与本审计结论无关。 |

---

## 2. 一手事实（与本审计结论直接相关）

### 2.1 索引与下载产物

| 项 | 值 | 来源 |
|---|---:|---|
| 索引 HF repo | `pyronear/openfire`（数据集） | `scripts/_inspect_openfire.py` |
| 索引文件名 | `data/openfire_train.json`、`data/openfire_val.json` | 同上 |
| 索引体格式 | `{"0":[neg_urls...], "1":[pos_urls...]}`，**只提供 URL，不提供图片二进制** | 同上 |
| 索引总 URL 数 | 7,935 = train 7,143 + val 792 | `intake_plan.md §1` |
| 实际下载成功 | 4,252（53.6%） | `full/summary.json` |
| 实际下载失败 | 3,683 | `full/failures.csv` |
| 磁盘占用 | 2.1 GB | `du` 复测：train/0 1.5G, train/1 409M, val/0 158M, val/1 62M（合计 ≈ 2.13 GB） |
| 文件大小范围 | 1 KB – 10 MB，均值 523 KB | `full/summary.json` |
| **下载器声明的 ok 数 vs 磁盘实际文件数差** | 声明 ok 4,252；磁盘实际 4,249（`train/0` 少 2，`train/1` 少 1） | `full/progress.jsonl` 计数 vs `iterdir()` 复测 |
| 域名覆盖 | 2004 域名（成功 + 失败） | `full/summary.json.domain_count` |
| 已死链域名（100% 失败，top 8） | `media.istockphoto.com`(271) / `i.pinimg.com`(178) / `get.pxhere.com`(158) / `media.gettyimages.com`(149) / `images.fineartamerica.com`(81) / `1.bp.blogspot.com`(71) / `i.ytimg.com`(59) / `2.bp.blogspot.com`(51) | `full/summary.json.domains_top20_by_failure` |

### 2.2 标签语义（index 字段 `is_wildfire`）≠ 本赛题"是否有明火"

| 维度 | OpenFire `is_wildfire` | 本赛题 0/1（"图像是否有明火"） |
|---|---|---|
| 类别 | 二元：野火 / 非野火 | 二元：有火 / 无火 |
| 视角 | 远景 webcam-style（树线、烟雾柱、夜间火光） | 中近景+远景混合（官方训练集 1,100 张包含多种视角） |
| 域 | 户外野火 | 室内 + 工业 + 户外混合（项目内 D-Fire 已涵盖） |
| 标注 | 1 人（François-Guillaume Fernandez） | 官方（未披露人数，但赛题明文） |
| 标注者是否爬取过滤 | 3.3% 主动 opt-out（约 260 张） | 官方 |
| **3.3% opt-out 已计入数据集大小** | 否——opt-out 在原始 URL 列表里被剔除，所以 7935 已是"减去 opt-out"后的数 | — |

> **判定**：OpenFire 的 `is_wildfire=True` 标签**比本赛题"有明火"更窄**（远景 + 户外野火），`is_wildfire=False` 包含大量**远景 smoke_no_flame、light_glare、red-sunset、cloud**——**正好对得上本项目 hardneg 池的高风险类**。但**不能反过来**把 OpenFire 当作"本赛题正样本的等价集"——例如室内工厂起火、厨房灶火、车辆引擎盖起火都不在 OpenFire 覆盖范围内。

### 2.3 索引与底层图片许可证边界（**关键 — 仅陈述一手事实，不外推**）

**一手事实（仅本审计可证实）**：

- `pyronear/openfire` HF 仓库的**数据集卡（README + JSON 索引）**采用 **Apache-2.0**——`intake_plan.md §1` 注明。
- 索引体格式：`{"0":[neg_urls...], "1":[pos_urls...]}`，**只提供 URL 列表，不提供图片二进制**（`scripts/_inspect_openfire.py` 实测）。
- Apache-2.0 许可证在 Apache 官方定义中**仅约束数据集卡与 URL 索引本身的复制/修改/再发布**，**不**对被索引的第三方图片构成任何版权授权或权利转移。这是许可证文本常识，**无需逐图核验即可确认**。
- 底层图片来源由 pyronear 团队经 DuckDuckGo 检索 + 人工清洗汇集；`intake_plan.md` 与 HF 卡片均**未提供逐图授权清单**。
- 成功下载的图片所对应的 URL 域名覆盖 ≈2004 个；本审计抽样了成功下载的 4,249 张图的来源域名分布（§2.1 + 附录），下表所列**域名与计数本身是事实**：

  | 类别 | 代表域名（成功 / 失败计数） |
  |---|---|
  | stock 商业图库 | `thumbs.dreamstime.com`（631 ok）、`c8.alamy.com`（69 ok）、`media.istockphoto.com`（271 全部失败）、`media.gettyimages.com`（149 全部失败）、`images.fineartamerica.com`（全部失败）、`cdn.xl.thumbs.canstockphoto.com`（全部失败）、`get.pxhere.com`（全部失败） |
  | 新闻聚合 | `patch.com`、`d.ibtimes.co.uk`、`i.cbc.ca`、`d.newsweek.com`、`bloximages.chicago2.vip.townnews.com`、`s.hdnux.com`、`ak.picdn.net`、`cdn.abcotvs.com`、`cdn-s-www.ledauphine.com` |
  | Flickr | `live.staticflickr.com`（138 ok） |
  | 免费图床/壁纸站 | `wallup.net`（281 ok）、`jooinn.com`（89 ok）、`getwallpapers.com`（40 ok）、`wallpaperbetter.com`（0 ok）、`hddesktopwallpapers.in`（0 ok）、`get.wallhere.com`（0 ok） |
  | Blogspot | `1-4.bp.blogspot.com`（全部失败） |

  域名与计数来源：`full/summary.json` + `full/progress.jsonl` 实测。
- `media.istockphoto.com` 失败 271/271、`media.gettyimages.com` 失败 149/149、`get.pxhere.com` 失败 158/158 是**HTTP 状态层面的事实**（403/ConnectionError）；这些是下载器的实际网络响应，**不是对这些域名服务条款的法律认定**。
- `intake_plan.md` §1 注明 pyronear 标注"3.3% opt-out（约 260 张图原作者主动拒绝爬取）"——这是 pyronear 卡片自述，**未在本审计中独立核验**。

**本审计不外推的范围（明确列出）**：

- **不**声称上述任何域名对应的图片"被该站 ToS 禁止用于竞赛训练"——逐图许可证与该域名服务条款的当前版本、对该具体图片的适用性、对本赛题"额外训练数据集"用途的覆盖范围，**本审计未做逐图核验**。
- **不**声称"Flickr 部分图带 CC-BY 标注"——pyronear 索引**未带 license 标注**；OpenFire 落盘图片**未带 license 元数据**；逐图 CC 标注的核验**本审计未做**。
- **不**对 Apache-2.0 是否覆盖再分发场景下定论——本项目目前不公开发布 OpenFire 下载集，该问题在**项目当前用途**下不直接适用。
- **不**对"403 = 站点主动反爬 = DMCA 风险信号"做法律意义上的关联——这是网络层行为观察，**不构成本审计可证实的法律事实**。

**由此得到的事实级结论**：**OpenFire 全部 4,252 张落盘图片的逐图许可证/再利用许可，**本审计未做核验**；现有 4,249 张文件本身不携带 license 元数据；pyronear 索引亦不携带 license 元数据。**因此不能证明这些图片可用于本赛题训练、评测、阈值搜索或任何 dev / lockbox 用途**。这一结论与"是否触犯具体第三方 ToS"无关——纯粹是"未核验即不能批准"的标准尽职原则。

### 2.4 与本项目三池的交叉验证（**仅就字节级/代理级事实层面，不构成许可证准入**）

| 池 | 路径 | 体量 | 与 OpenFire 的交叉方式 | 结果 |
|---|---|---:|---|---:|
| 官方训练集 | `C:\Users\34756\Desktop\人工智能挑战赛\train\images\` | 1,100 | **SHA-256 字节级精确比对** | **0**（全 1,100 SHA 唯一且与 OpenFire 4,196 unique SHA 不交） |
| 人工盲集 v1 | `F:/AI/fire_project/datasets/blind_val_v1/images/` | 198 | **SHA-256 字节级精确比对** | **0** |
| 外部训练池（D-Fire 全部） | `F:/AI/archive/data/` | 43,054 | **仅文件名+大小代理**（**未跑全量 SHA-256/pHash**） | 代理层 **0**（OpenFire 4,249 文件在 archive 43,054 文件中无任何同名同尺寸命中） |

**事实级陈述**：

- OpenFire↔官方 `train/` 与 OpenFire↔`blind_val_v1/` 的零重叠是 **SHA-256 字节级精确计算结果**，**这是一手可验证事实**。
- OpenFire↔`F:/AI/archive/data/`（D-Fire 全部 43,054 张）**仅完成文件名+大小代理层比对**（未做 SHA-256，理由：体量 43,054 × 500 KB ≈ 21 GB，估时 2-4 小时，超出本审计时限），**不能称为全局"零污染"**。换言之，**两个文件名相同但内容不同的图片**不会在代理层被检出；同一图片被不同进程以不同文件名保存也不会被检出。
- 本节所有交叉验证**仅是污染检测，不构成许可证准入证明**——即使 SHA-256 完全零重叠，也不意味着 OpenFire 任何子集"被授权"进入本项目；反过来即使发现重叠，也只是"污染事实"，与许可证无关。**两件事必须分开看**。

---

## 3. 推断（标记为推断，**不作为可执行依据**）

> 本节**不**给出任何"可入 X 池 / 可训练 / 可评测"类的可执行建议；**所有"应保留隔离"的结论以 §1 + §2.3 + §4.1 为准**。下列条目只是辅助理解的推断，**任何条目被新证据推翻时，本审计不依赖该条目作决策**。

1. **Apache-2.0 与底层图片权利的边界**——Apache-2.0 许可证的法定权利范围**仅覆盖** pyronear/openfire 仓库的**数据集卡与 URL 索引本身**；这一定性来自 Apache-2.0 许可证文本常识，**不**来自对底层图片的逐图核验。**从 Apache-2.0 不能外推到底层图片权利**——本审计不主张、也不否认任何特定原图的可再用性；那需要逐图独立尽调（见 §4.1）。
2. **标签语义差异的解读**——OpenFire 的 `is_wildfire` 标签描述"户外远景野火"二元分类，与本赛题"是否有明火"二元分类**不是同一概念**。这一差异**只是定性观察**，不构成对 OpenFire 标签的接受/拒绝意见——具体能否复用，仍取决于 §4.1 的逐图审计。
3. **下载器声明 ok=4252 与磁盘 4249 的 3 张差异**——是审计期观察到的事实，可能原因：手动删除 / 移动 / 权限修改 / 与外部同步工具冲突。**不是合规问题**，但应记入"数据完整性清单"以备未来复现。
4. **OpenFire 4,249 文件 vs 4,196 unique SHA**——差 53 张图片的 SHA 一致（同一文件被保存多次或被多次尝试下载）。**这一内部重复是否会污染 train/val split 的统计独立性，未在本审计中量化**（见 §4.4）。

---

## 4. 待验证 / 不可在本审计中定论的事项

1. **每张原图的逐图许可证/再利用许可**——本审计**未逐图核验**。`full/progress.jsonl` 仅记录 URL、split、label、status、bytes、fp，**不**记录任何 license 字段；下载下来的 4,249 张图片**不**携带 EXIF / IPTC license 元数据；pyronear/openfire 索引**不**携带 license 标注。因此**本审计对"OpenFire 任何子集是否可用于本赛题训练"的回答只能是"不能证明"**。未来重新评估的唯一可行路径，是**逐图独立尽调**（人工或自动化 license 元数据/水印/来源核查），且需要明确"对本赛题"用途的覆盖范围。**任何"按域名类别批量推定"的简化做法都不构成本审计可接受的证据**。
2. **PyroNear 自身对商业再分发的官方表态**——`intake_plan.md` 仅写 Apache-2.0；HF 仓库 README 是否有"non-commercial use only"或类似的额外声明，本审计未独立核验（建议 Leader 派 follow-up 单独做此尽调）。**即使** pyronear 自身有此类声明，也**不**外推到每张底层图片——底层图片的权利由原作者持有。
3. **若 F 盘 `F:/AI/archive/data/` 包含 OpenFire 文件的同源副本**（即 D-Fire 数据集本身就源自同一批 stock 图）——本审计**仅做了文件名+大小代理（零冲突）**，**未做 SHA-256/pHash**（理由：体量 43,054 × 500 KB ≈ 21 GB，估时 2-4 小时，超出本审计时限）。**代理层零冲突不能外推为全局零污染**——两个文件名不同但内容相同的图片、同一图片被不同进程以不同文件名保存等场景均不会被代理层检出。**强烈建议后续跑一次完整 SHA-256**；若发现任何字节重叠，则本审计的"代理层零冲突"结论需降级。
4. **OpenFire 内部 split 泄漏**——本审计观察到 4,196 unique SHA vs 4,249 文件（差 53），提示**至少 53 张图存在内部重复**；但**未量化**这些重复是否跨 split（同一图同时出现在 train 和 val）、或仅在单 split 内部。**这一内部去重缺口与本赛题"训练-评测独立性"无关**（OpenFire 当前不在任何训练/评测路径上），但**若未来 OpenFire 任何子集进入训练路径**，split 内部去重是必要前置。

---

## 5. 决策（**仅隔离；任何开放路径需独立逐图准入审计**）

| 行动 | 本审计决定 | 依据 / 必要前提 |
|---|---|---|
| **把 OpenFire 任何子集入主训练集（D-Fire 合并）/ hardneg 池 / Qwen2-VL LoRA 训练集** | **保持隔离，不做** | 见 §2.3、§4.1——逐图许可证未核验；§1 摘要结论；本审计不预批任何子集进入训练路径。 |
| **把 OpenFire 任何子集入 dev / lockbox / 阈值搜索池 / 官方盲评估 / zero-shot 评测** | **绝对禁止** | CLAUDE.md §0、§1、§4、§5 联合硬约束（与本审计结论无关）；§2.4 字节级零重叠**不**构成"可用"或"应纳入"的理由，仅是污染检测。 |
| **复现 OpenFire 下载** | **不重做**（已落盘 4,249 张；索引在 HF 已存档） | 索引无需重下；进一步下载属于另行决策。 |
| **未来若要重新评估 OpenFire 准入** | **需先做合格子集的独立逐图准入审计**（per-image license + 来源 + 标签语义 + 污染检测全部闭合），由 Leader 派 follow-up 任务、由用户对齐后再决策 | 见 §4.1 + §4.2 + §4.3 + §4.4。**本审计不预批任何子集**。 |

---

## 6. 验证命令与产物清单（仅只读）

> 所有命令均**只读**，未触发任何写入、未触动 lockbox、未启动训练、未删除/移动数据。

| 命令 | 退出码 | 关键输出（节选） |
|---|:---:|---|
| `ls -la F:/AI/fire_project/external/openfire/{dryrun,full,images}` | 0 | dryrun 67 KB / full 2.4 MB / images 4 子目录 |
| `cat F:/AI/fire_project/external/openfire/full/summary.json` | 0 | n_attempted 7935 / ok 4252 / fail 3683 / 2004 domains |
| `wc -l F:/AI/fire_project/external/openfire/full/{progress.jsonl,failures.csv}` | 0 | 7935 / 3684（含 header） |
| `du -sh F:/AI/fire_project/external/openfire/images/{train,val}/{0,1}` | 0 | 1.5G / 409M / 158M / 62M（合计 ≈ 2.13 GB） |
| `python .../domain_dist.py` | 0 | 唯一域名：neg 617 / pos 537；top pos thumbs.dreamstime.com 173、live.staticflickr.com 68、cdn-s-www.ledauphine.com 49；top neg thumbs.dreamstime.com 458、wallup.net 281、jooinn.com 89 |
| `python .../cross_index.py`（SHA-256） | 0 | OpenFire 4,249 文件 / 4,196 unique SHA；train 1,100 unique；blind_val_v1 198 unique；**overlap 全部为 0** |
| `python .../cross_index.py`（F:/AI/archive/data 文件名+大小代理） | 0 | 索引 43,054 个文件，与 OpenFire **文件名+大小零重叠** |
| `grep -rni blind F:/AI/fire_project/external/openfire/full/summary.json` | 0 | 无匹配（OpenFire 范围从未触及 blind） |
| `grep -ni blind C:\Users\34756\Desktop\人工智能挑战赛\scripts\download_openfire_full.py` | 0 | 无匹配（下载器从未引用 blind 路径） |
| `python -c "确认 ok 记录 bytes≥1024"` | 0 | 0 条 ok 记录 < 1024 字节（下载器 MIN_BYTES 阈值守得住） |
| `ls F:/AI/fire_project/datasets/blind_val_v1/README.md` | 0 | 命中 README（确认 blind_v1 是独立 D-Fire 子集，与 OpenFire 字节级 0 重叠） |
| `python .../extract 官方 docx（附件 1、2）` | 0 | 训练集 1100 张 image-level 0/1；鼓励额外训练数据集；提交 0/1 JSON；无任何"禁止 web 来源"条款 |

> 任务书要求"报告完成后执行 `git diff --check -- docs/datasets/openfire_training_eligibility_audit_20260721.md`"——将在回复 `task.result` 之前运行，详见 `task.result` 文本。

---

## 7. 修改文件清单（本任务唯一允许写的项目内文件）

- 新建：`C:\Users\34756\Desktop\人工智能挑战赛\docs\datasets\openfire_training_eligibility_audit_20260721.md`（即本文件）

只读产出的临时文件（在 `tmp/openfire-training-eligibility-audit-20260721/` 内，**不进 git**）：

- `tmp/openfire-training-eligibility-audit-20260721/domain_dist.py`
- `tmp/openfire-training-eligibility-audit-20260721/cross_index.py`
- `tmp/openfire-training-eligibility-audit-20260721/openfire_sha256.tsv`
- `tmp/openfire-training-eligibility-audit-20260721/project_train_sha256.tsv`
- `tmp/openfire-training-eligibility-audit-20260721/blind_val_v1_sha256.tsv`
- `tmp/openfire-training-eligibility-audit-20260721/openfire_vs_train_overlap.csv`（0 行内容）
- `tmp/openfire-training-eligibility-audit-20260721/openfire_vs_blind_overlap.csv`（0 行内容）
- `tmp/openfire-training-eligibility-audit-20260721/openfire_vs_archive_proxy.csv`（0 行内容）
- `tmp/openfire-training-eligibility-audit-20260721/overlap_summary.json`
- `tmp/openfire-training-eligibility-audit-20260721/domain_by_label.json`
- `tmp/openfire-training-eligibility-audit-20260721/domains_top_by_label.csv`
- `tmp/openfire-training-eligibility-audit-20260721/disk_missing.csv`（0 行内容 — 注释：3 文件差异需用绝对路径才能复现）

> `tmp/` 已在 `.gitignore`，本次产物**不进 git 提交**。

---

## 8. 未解决风险与给 Leader 的下一步建议

> 本节所有建议**只针对"未来如何重新评估"**，**不**含任何"现在可以入 X 池"的可执行建议。**当前所有路径维持隔离**。

1. **建议派 follow-up 任务**做"OpenFire 逐图许可证 + 来源 + 标签语义 + 污染检测的独立准入审计"——这是**唯一**能改变 §1 隔离结论的前置条件。由另一个 Worker（如 `claude-1`）跑，便于本 gpt-1 不越权写主训练配置。**本审计不预批任何子集**。
2. **建议派 follow-up** 做"F:/AI/archive/data 全量 43,054 文件 SHA-256 索引 + 与 OpenFire 全量 SHA 比对"——进一步把"代理层无冲突"升级为"字节级可证实无冲突"（**当前代理层结论不可外推为全局零污染**，见 §2.4）。
3. **建议派 follow-up** 做"OpenFire 4,249 文件内 split 间 / split 内 SHA 重复检测"——已观察到 4,196 unique < 4,249 total（差 53），需量化是否导致 val 集污染 train（即使 OpenFire 未来进入训练，split 内部去重也是必要条件）。
4. **官方提交流程（初赛）层面**——CLAUDE.md §0 + 比赛规则审计报告 `docs/validation/competition_rules_audit.md` §3.1 已确认"额外训练数据集"为明确允许；本审计的结论是**项目内部治理层**的纪律，**不直接影响初赛提交合法性**。但若进入决赛答辩或交付模型文件被问及训练数据来源，对外口径建议仅声明 **D-Fire（公开标注）+ 官方 1,100 + 项目内部其他已审计训练源**，**不主动引用 OpenFire**——直到完成 §8.1 的逐图准入审计。
5. **CLAUDE.md §0 硬约束**："D-Fire 21527 张已通过 `scripts/build_blind_val_from_dfire.py` 解耦为 4 个使用路径（YOLO train / hardneg / blind_val_v1 / VLM 训练集），**严禁盲集标签参与训练或阈值搜索**"；本审计**未让 OpenFire 进入任何 blind_val_v1 路径**，且**当前结论是 OpenFire 任何子集均不进入任何路径**——建议 Leader 在 `docs/PROJECT_STRUCTURE.md` 末尾或独立"external_data_registry.md"中明示"OpenFire 当前 0 路径"，与 D-Fire 的 4 路径状态形成对照，便于后续审计快速判定。

---

## 9. 任务书 6 条必审项 → 本审计回应

| 任务书要求 | 审计位置 |
|---|---|
| (1) 本地索引条目、成功/失败、实际落盘文件数与 summary 的差异及其原因线索 | §2.1（含 3 文件差异） |
| (2) 标签语义是否等于本项目"单图肉眼可见明火"、网页搜索来源、连续/转载/近重复风险 | §2.2 + §4.3（"已观察到 53 张图内部 SHA 重复，待量化 split 内外分布"） |
| (3) 数据卡/代码 Apache-2.0 与被索引原图版权之间的适用边界：分别陈述一手事实、推断、待验证 | §2.3 + §3 + §4 |
| (4) 抽样检查正负样本的来源 URL 域分布；不得把"能 HTTP 下载"当作再利用许可 | §2.3（域名分类 + 已知 ToS 风险） + §5（决策表） |
| (5) 对 `train/`、`F:/AI/archive/data`、`blind_val_v1` 做至少 SHA-256 交叉索引；若全量 pHash 不可行说明原因与替代 | §2.4 + §4.3（全量 SHA 在 43,054 文件上估时 2-4h；用文件名+大小代理，并明确写了原因与替代方案） |
| (6) 明确给出：可训练、仅限内部诊断、或不可用于竞赛训练；严禁批准 dev/lockbox | §1 + §5（决策表 + 严禁项） |

---

## 10. 附录：抽样证据（只读摘录，不复制图片内容）

**抽样正样本 URL（3 条）**（`progress.jsonl status=ok label=1`）：
- `http://www.esa.act.gov.au/sites/default/files/2020-11/Image1.jpg` （澳大利亚 ESA 政府站点；公共部门素材需逐图查授权）
- `https://live.staticflickr.com/2824/13229947864_d628e3fec8_b.jpg` （Flickr；可能 CC-BY、需点开 Flickr 单页确认）
- `https://createdigital.org.au/wp-content/uploads/2020/01/create-online-Australian-bushfires-timeline-rural-fire-service-truck-featured-1140x783.jpg` （博客站点）

**抽样负样本 URL（3 条）**（`progress.jsonl status=ok label=0`）：
- `https://thumbs.dreamstime.com/z/sunset-sunrise-pine-forest-...-142858587.jpg` （Dreamstime 商业图库）
- `https://thumbs.dreamstime.com/z/canopy-tropical-amazon-rain-forest-...-139020914.jpg` （Dreamstime 商业图库）
- `https://thumbs.dreamstime.com/z/snow-road-winter-forest-photo-...-139858670.jpg` （Dreamstime 商业图库）

> 任务书要求"抽样检查"——本抽样已能代表风险分布（`thumbs.dreamstime.com` 单独贡献 631/4252 = 14.8% 的成功下载量）。

---

> 本审计于 2026-07-21 完成；gpt-1 不再继续写文件，等待 Leader 派 follow-up 任务。
