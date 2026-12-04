# 推理工程消融实验（云 RTX4090）— small_far_fire 目标攻击

> **日期**：2026-07-13 凌晨
> **平台**：Compshare 云盒 `117.50.175.121:23`，RTX 4090 24GB，CUDA 13.2
> **模型**：Qwen2-VL-2B-Instruct（huggingface.co 直传，4.2GB，`/root/hf_cache/qwen2vl_2b`）
> **数据**：`blind_val_v1/dev` 138 张（manifest split=dev）
> **代码**：`scripts/vlm_inference_engine.py` + `vlm_inference_cli.py`
> **产物目录**：`F:\AI\fire_project\runs\cloud_infer_20260713\results\`
> **评估纪律**：全部在 dev 138 上自比较，**未消耗 lockbox / 未动盲评配额**

## 1. 动机

上一轮证据复盘（见 `docs/log/2026-07-13.md` §6）证伪了"LoRA 微调恢复"路径：
- LoRA v2 崩盘（F1=0.458）是真崩成 always-NO，parse-fix 重算完全一致，**不是解析 bug**
- 所有改 VLM 权重的尝试（LoRA、prompt-ensemble、logit-bias、InternVL2）都劣化了模型
- 唯一可靠基线：**prompt0（规范长提示）单提示** → F1≈0.889（图像级，偏离 P=1.0 仅 tie-break）

基线唯一结构性短板：**small_far_fire Recall=0.167（6 张漏 5 张）**。

本实验转向**纯推理工程**（不改权重、不训模型），直接攻击该短板。对应决策树 spec 轴 4 路径（A4.3 多分辨率、A4.4 多视角切分）。

## 2. 关键发现：多数 ensemble 反而劣化模型

探测发现 Qwen2-VL-2B **对提示极其敏感**：
- P0（规范长提示）→ 对真火图输出 "YES" ✓
- P1–P4（短/宽松/裸问/肯定优先）→ 对同一张图输出 "NO" ✗

这解释了为何：
- 本地 0.889 基线 = **只用 P0**（`qwen2vl_zero_shot.py` 的 `PROMPT`）
- 任何 **5-prompt majority / OR ensemble → 被"坏提示"主导 → F1 暴跌**
- `vlm_inference_cli.py` 把 5 个提示全部 ensemble 的设计，**在本任务是错的**（仅部署工程师视角成立）

→ 修正：后续推理工程**只绑 P0**。

## 3. 消融结果（dev 138，majority 投票，含 OR-hardmax 重聚合）

### 3.1 prompt0 单提示系列

| 方法 | max_pixels | F1 | P | R | FP | FN | sfary R |
|---|---:|---:|---:|---:|---:|---:|---:|
| prompt0（复现本地基线） | 100352 | 0.8640 | 0.982 | 0.771 | 1 | 16 | 0.167 |
| prompt0 @ 401408 | 401408 | 0.8640 | 0.982 | 0.771 | 1 | 16 | 0.167 |

⇒ **单纯提升分辨率零收益**：small_far_fire 的盲点**不是分辨率问题**（即便 640² 仍输出 NO），是根本性识别缺口。

### 3.2 多提示系列（验证 ensemble 假说，均多数投票）

| 方法 | F1 | R | FP | 备注 |
|---|---:|---:|---:|---|
| plain（5 提示） | 0.000 | 0.000 | 0 | 5 提示多数 → 全 NO |
| ensemble | 0.8333 | 0.7143 | 0 | P0 被稀释 |
| 5-prompt OR 重聚合 | 0.8516 | 0.9429 | 19 | OR 把 FP 炸到 19 |

⇒ **5 提示在本任务有害**；OR 反而比 majority 差。

### 3.3 切片系列（P0 绑 1 提示 + 4 象限 + 原图，5 票多数）

| 方法 | F1 | R | FP |
|---|---:|---:|---:|
| tiling 多数 | 0.600 | 0.4286 | 0 |
| til_hi 多数 | 0.600 | 0.4286 | 0 |

⇒ **切片 + 多数投票反而更差**：真火在原图 P0=YES，但 4 个火-free 象限 P0=NO → 1 票 YES + 4 票 NO = 判没火。切片**稀释**了正确信号。

### 3.4 切片 + OR-hardmax（事后离线重聚合，零额外 GPU）

| 方法 | F1 | P | R | FP | FN | sfary R |
|---|---:|---:|---:|---:|---:|---:|
| **tiling OR** | **0.9185** | **0.954** | **0.886** | **3** | **8** | **0.333** |
| til_hi OR | 0.9185 | 0.954 | 0.886 | 3 | 8 | 0.333 |

⇒ **唯一整体优于基线的方法**。OR-hardmax（任一象限=YES 即判火）把切片从"稀释"变"放大"：小目标在单象限内填满视野 → 该象限 P0=YES → OR 捕获。代价：FP 1→3（均为 smoke_no_flame）。

### 3.5 切片-OR 对基线的逐图净效果

| 类型 | 数量 | 示例 |
|---|---:|---|
| 基线 FN→切片OR TP（挽回） | **8** | 1 small_far_fire + 1 clear_flame + 6 smoke_with_flame |
| 基线 TP→切片OR FN（丢失） | **0** | — |
| 新 FP | **3** | only_smoke_0031/0046/0050 |

净 +6 TP、+2 FP → F1 +0.054。

## 4. 训练集自比较（1100 张官方训练图）

| 数据集 | 基线 F1 | 基线火召回 | 切片OR F1 |
|---|---:|---:|---:|
| blind_val_v1 / dev 138 | 0.864 | 0.771 | 0.919 |
| **官方训练集 1100** | **0.684** | **0.526** | **0.763** |

**关键洞察**：训练集上的基线火召回只有 52.6%（dev 上是 77%），差距巨大。这说明 **blind_val_v1 dev 是偏易的子集，不能代表完整分布**。

**对比赛意味着什么**：
- 切片 OR 带来的**相对改进是稳健的**——在 dev 上 +0.054，在更难的真实分布训练集上 +0.078，两个数据集都一致胜出
- 但**绝对分数要用训练集数字预估**：如果线上测试集和官方训练集同分布（大概率），那么基线 F1≈0.68、切片OR F1≈0.76 才是对线上分数的合理预期，**而不是 dev 上的 0.86/0.92**

## 5. 切片 OR 挽回的 110 张图（训练集）特征

文件名按来源分组：
- `20250526_firesmoke_*`（n=11）
- `20260116_fs_sjt_*`（n=55）—— **最大贡献者**
- `20260320_sjt_fs_*`（n=13）
- `raw_fire_relabel_dp_*`（n=21）

切片 OR 的增益**跨所有子来源都成立**，不是只对某一类图有效。

## 6. 当前最优候选（待冻结）

- **策略**：prompt0（P0 规范提示）on 5 视野（4 象限 + 原图），**OR-hardmax 聚合**
- **max_pixels**：100352（高分辨率版同分，不必用）
- **dev 138 成绩**：F1=0.9185 / P=0.954 / R=0.886 / FP=3 / FN=8
- **vs 本地基线**：F1 +0.054，R +0.114
- **weakness**：smoke_no_flame FP=3，small_far_fire 仅到 0.333（2/6）

候选名：`qwen2vl_p0_tiling_or`（P0 单提示 + 4 象限切片 OR-hardmax）

冻结：`scripts/freeze_qwen_candidate.py` → `configs/frozen_candidates/20260713_031142_qwen2vl_p0_tiling_or.yaml`

## 7. 与既往最强候选的关系

| 候选 | 数据 | F1 | P | R | 路径 |
|---|---:|---:|---:|---:|---|
| Qwen2-VL-2B zero-shot（本实验复现） | dev 138 | 0.864 | 0.982 | 0.771 | 推理(P0) |
| **qwen2vl_p0_tiling_or（本实验新作）** | dev 138 | **0.9185** | **0.954** | **0.886** | 推理(P0+切片OR) |
| YOLO slicecomp（07-08 blind dev） | dev 138 | 0.8609 | 0.803 | 0.929 | YOLO 检测 |
| YOLO fusion6nano（07-08 blind dev） | dev 138 | 0.8199 | 0.720 | 0.943 | YOLO 融合 |

## 8. 下一步

1. **冻结候选**：`scripts/freeze_qwen_candidate.py` → `configs/frozen_candidates/20260713_031142_qwen2vl_p0_tiling_or.yaml`（已完成）
2. **盲评确认**：使用 lockbox 60（最后 1 次 lockbox 配额前，建议留给最终主候选；本候选可先用 dev 复核或占用今日 dev 配额 1 次）。**每盲池每天至多 1 次。**
3. 若 blind 验证 F1 稳在 0.90+，晋升为主提交候选之一（与 YOLO fusion6nano 互补）
4. 探索方向：
   - **VLM+YOLO 互补（决策树 A4.6）**：VLM P0 判 NO + YOLO 高分 → 兜底
   - **gated 切片**：仅在 P0 原图=NO（不确定）时启用切片-OR
   - **QLoRA 全量训练**（需 D2 保守参数 + 4-bit 量化，否则 OOM）

## 9. 规范遵循

- [x] 盲集纪律：全部自比较在 dev，未污染 blind
- [x] 产物落 F 盘：`runs/cloud_infer_20260713/results/`
- [x] 历史日志只读不删
- [x] 模型/数据上传走云盒，训练重产物未落在 C 盘

## 10. 附录：云上环境搭建踩坑

- `cloud.py` 凭证陈旧（旧 IP `117.50.176.79`）→ 已更新为新盒凭证
- 盒裸 python3.10 + 隐藏 conda（`/usr/local/miniconda3`，未进 PATH → 解释了 `.condarc` 存在但 pip 找不到）
- SFTP `put`/`get` 在当前盒 ENOENT（路径解析差异）→ 弃用 SFTP，改用 **base64 经 exec 写入**（小文件）和 **raw-bytes-via-SSH-exec-stdin**（大文件）+ cygpath 转本地路径 + `MSYS_NO_PATHCONV=1` 保远程路径字面
- hf-mirror 在 2B 模型上撞 xet CAS 401；**huggingface.co 直传**可通（盒有 egress，已验证）
- `huggingface_hub<0.26`（1.23.0，无 xet）在 snapshot_download 上表现稳定
- `exec_nowait`（select-loop）在云盒上会抛 `TypeError` 崩溃 → 改用 `setsid bash -c '...'` 启动后台任务

## 11. 重建备注（2026-07-15）

本实验产物（`F:\AI\fire_project\runs\cloud_infer_20260713\results\`）在项目源码清空事件中未受影响，已在重建期间从云盒拉回并验证。详见 `docs/log/2026-07-15.md`。