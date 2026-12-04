# F_official G0 材料执行报告（2026-10-16）

**任务书：** `docs/coordination/F_official工程与正式推理完整任务书_20261016.md`
**执行模块：** `scripts/f_official_score_reuse_20261016/`（独立日期模块，20 个源码文件，source release SHA `e4ac25d3b75f06d2a76f7a5e0bf3b9b89a4ef7f15323407ae4002dfeacbb0824`）
**运行目录：** `F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016/`
**当前状态：** `INPUTS_VERIFIED` → `ENGINEERING_VERIFIED` → `G0_DRAFT_WRITTEN`；**正式评分未启动**，等 R 签署 G0。

**一句话：** CPU 准备与自测全部通过、A31（31 张）＋B17（17 张）训练锚点在新旧路径上差异**全为 0.0**、F 标签差 0、尾批 [16,15]/[16,1] 复现、手工像素指纹一致——执行方已交完整 G0 unsigned 草案（SHA `29cba9a22f9b557a1380317ae474add8a5f2d3a8bfbf490785f3d88e6b754b03`），**不自签、不代传，等 R 审核签署**。

---

## 1. 身份 SHA（完整）

| 项目 | SHA256 |
|---|---|
| 协议（file / object） | `60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe` / `ce5032edcac82b38acacfbe79987ef9a30dfc8e31b46dba9ef46f3c653156057` |
| 原 F 包（逻辑，28 成员逐一字节核验） | `4cf9928920a3ceac06c7bba13d918caa2b2e63c248fb9b0d750fee26d1e09bf1` |
| 原包 manifest / config | `1e4a26a8ed58cd5c71114c2a35891c7bb3429da15606e088170bf716f8e53e5e` / `6d25cbd25373ec182f944a0c8981d63f49a6746568c8d3dbff4e724856b0dfb5` |
| 新源码 release（20 文件） | `e4ac25d3b75f06d2a76f7a5e0bf3b9b89a4ef7f15323407ae4002dfeacbb0824` |
| 正式成员表 names / members | `a088c3eaf9d0fe161a8aeb5da9c374eb521bd26cd1e24bf373be345ce228180d` / `472f3047e118341cf5a5f390f6d8ed45087dcdb4259342ddc81d8017393e7372`（members 文件 `8ef7aea7291f8d156a512c7e7bb3023cfe00615516ae4ac5666327513c24d905`） |
| 分片计划 / 测试 manifest | `939eb562e6e808b423df7991659e19579666c4bc231e0fc582ab7080856f75ee` / `733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7` |
| 视觉概率源 CSV（复用） | `f2506df15b016a51393cb181d09dac58e041ba6ea3f699c19789800faa4012d9`（列 `old_visual_score`） |
| V_official 已接受 JSON（桥对照） | `6b558cb93fcd0ea993d8093823ca31cc201a10c78bc96a04b5574492293e938b` |
| A31 计划 / A31 视觉 CSV | `625b7805289fe36d8992094a9b0082a5cc427ccd81b2c3438fc6e9e05dceb818` / `de7ab71dda036339959b627184b3055324f43d2eb2ba86e526f8903880583bec` |
| 训练折叠 CSV（B17 选择源） | `30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d` |
| 环境记录 / 源码绑定 | `a2636e5bdd97b0d305a28dbbea1a4310647b179f8560b2a805f5b74b6046a93e` / `3dbbd7d58ac315b54c4726ac6c287edf81b79c2618c0d670d8e8ee65ed34d924` |
| 封存 SHA256SUMS / 视觉复用桥 | `df418d35d328be6180a78a5d4d76b8efd2cd41ccab74412acb18cbfaa62b5944` / `9178e5aeec1bf11b6ae79107c8c55291202f22a25f83e6a8d43954a0da2ee69c` |

**旧源码引用方式：**全部原代码调用（`load_pack` / `score_images` / `_named_pil_sources` / 完整 F 入口）均以仅含原包 `code/` 的 PYTHONPATH 隔离子进程执行，`pack_runner` 在每个回执中记录实际导入的 `__file__`，并断言全部位于包目录内（推断/泄漏测试见 CPU 电池）。

**环境：** `F:/AI/fire_yolo/Scripts/python.exe`（Python 3.11.0）；torch `2.11.0+cu128`、CUDA runtime 12.8、cuDNN 9.19.0、ultralytics `8.4.78`、PIL 12.2.0、numpy 2.4.4、cv2 4.13.0、transformers 4.57.6；GPU NVIDIA GeForce RTX 4060 Laptop（8188 MiB，驱动 610.47）；Windows 10.0.26100；`pip check` 见环境文件。

## 2. CPU 准备与自测（P0）

- 5313 张测试图逐图字节重哈希（两独立来源交叉：分片计划 vs 官方 manifest，0 不一致）；成员身份复现冻结值 `472f3047…`。
- 视觉复用桥（显式、非默认）：所选 `old_visual_score` 列在其冻结阈值 `0.014730332884937525` 上重算 V_official 与已接受 JSON **完全一致（0 标签差、1530 正）**；旧 V_official 回执未记录运行期 TF32 状态，不作任何此类声明。
- **CPU 电池 12/12 通过 + pytest 0**（`inputs/cpu_battery_receipt_20261016.json`，`90590563…`）：阈值精确边界（`nextafter` 两侧）、普通 `sum/3` 与 `fsum` 判别、全 5313 成员正负例（缺/多/重复键、float/bool/字符串值、重复键、NaN）、视觉桥 4 类拒绝、G0 5 类拒绝、恢复引擎（有效片不重算/损坏片拒绝/SCORED 提升/失败保全/RUNNING 不抢占/显式接管）、灰度/EXIF 旋转/小图/横图 fixture 对照原 PIL 帮助器、协议突变拒绝、canonical 协议路径 pin 回归、GPU 分类器回归。
- `verify --stage inputs`：**12/12 检查通过**（`inputs/verify_inputs_receipt_20261016.json`，`5ad2c1cb…`），含 pack 二次独立复验、96 图抽样重哈希、封存校验与源码快照零漂移。

## 3. GPU 锚点（P1，A31＋B17）

**设置（前向前固定）：**原完整 F 入口（`scripts.f1_candidate_delivery_20261007.predict --device cuda --batch 16`，仅包导入）对照新 YN-only 路径（原 `score_images`，rect=False、batch 16、FP32、TF32/benchmark 全关）；两组参考与新路径各自加载冻结权重（跨进程重载对照）。

**GPU 前置：** `IDLE_OK`（占用 2233 MiB 无 material 计算进程；WDDM 桌面基线语义与原始证据见 `engineering/gpu_preflight_20261016.json`，`0ec7e084…`）。

| 组 | per-seed 最大绝对差（3 seed） | yn_mean | 视觉复用 | 融合 F | F 标签差 | 尾批（configured=16） |
|---|---|---|---|---|---|---|
| A31（31 张） | 0.0 / 0.0 / 0.0 | 0.0 | 0.0（对照 attempt4 记录值） | 0.0 | **0** | [16,15] 双向复现 |
| B17（17 张） | 0.0 / 0.0 / 0.0 | 0.0 | 0.0（参考投影） | 0.0 | **0** | [16,1] 双向复现 |

- 回执：`engineering/a31_anchor_receipt_20261016.json`（`3cee85ab…`，对象 `1df2bfc5…`）、`b17_anchor_receipt_20261016.json`（`63fc884f…`，对象 `d23a0c8b…`）、`anchor_comparison_20261016.json`（`14696761…`，对象 `d656b6fbe340f4f8f5ec2e195289357d1acfaf1b6ae797614c351d9f9df6b0ec`）。
- `verify --stage engineering`：**9/9 检查通过**（`e7c38069…`）——从原始 CSV 独立重算全部门、像素指纹重跑、导入路径再断言、比较绑定。
- **48 张锚点清单与像素**：A31 31 张＋B17 17 张（9 正/8 负），逐图像素指纹（原 PIL 帮助器）与字节 SHA 见 `inputs/a31_images_20261016.json`（`a69698f5…`）与 `inputs/b17_images_20261016.json`（`0e63d068…`）。
  - A31：`0ceaac62c19eb77b75d3d34475d3615e_07500.jpg, 20250526_firesmoke_00019/00035/00455/00969/01263.jpg, 20260116_fs_sjt_00000/00155/00191/00217/00418/00448/00492/00552/00622/00704/00864/00947/00955/00982/01062.jpg, 20260320_sjt_fs_1299/1482/1736/1746/2012/2095.jpg, raw_fire_relabel_dp_20327/20374/20493/20544.jpg`
  - B17：`20250526_firesmoke_00224.jpg, 20260116_fs_sjt_00081/00323/01081/00767/00023/00460/00313.jpg, 20260320_sjt_fs_1922/1939/1554.jpg, raw_fire_relabel_dp_20550/20422/20455.png/20435.jpg, 0ceaac62c19eb77b75d3d34475d3615e_07705.jpg, 20250526_firesmoke_00336.jpg`（选取规则：`SHA256("F17|"+文件名)` 升序、每来源家族取最小秩者、15 家族后按秩补齐、排除全部 A31 成员）

## 4. 用时与正式预测 ETA

- 锚点实测：A31 参考全程 33.3s；B17 参考 25.0s；YN-only 单 seed 31 图 4.7/4.7/4.5s、17 图 4.3/4.2/4.1s（均含模型加载）。
- 正式评分 ETA（33 片＝30×512＋3×193，逐片 1 次模型加载）：按实测外推每片约 16-17s（末 3 片约 9s）→ **GPU 段约 9-11 分钟**；merge/derive/accept（含独立全量复算与负例）约 3-6 分钟 CPU。总计约 15 分钟内，本地 GPU、零付费。

## 5. 披露：执行方工程缺陷修复与被替代产物账（透明）

本轮 prepare 共 7 次执行、锚点仅在**最终修订**上运行一次。全部缺陷为非数值工程缺陷（路径/聚合/门语义），修复逐一记录、现场保留，不涉任何评分、标签或阈值改动：

| 站点（`F_official/` 下） | 记录 | 原因 |
|---|---|---|
| `attempt1_prepare_failed_20261016` | `PREPARE_FAILURE_RECORD_20261016.json` | #1 电池嵌套元组 TypeError |
| `attempt1_prepare2_failed_20261016` | `PREPARE_FAILURE_RECORD_2_20261016.json` | #2 陈旧别名 NameError；同时披露并修复 canonical 路径比较缺陷（相对 `--protocol` 使 file pin 与 verify_pack 分支被跳过） |
| `attempt1_prepare3_superseded_20261016` | `PREPARE_SUPERSEDED_RECORD_3_20261016.json` | verify/package 的 sealed 文件名硬编码 |
| `attempt1_prepare4_superseded_20261016` | `PREPARE_SUPERSEDED_RECORD_4_20261016.json` | GPU preflight 误把 WDDM 桌面基线当占用 |
| `attempt1_prepare5_superseded_20261016` | `PREPARE_SUPERSEDED_RECORD_5_20261016.json` | sealed 校验行按前缀分类与源码文件名碰撞 |
| `attempt1_prepare6_superseded_20261016` | `PREPARE_SUPERSEDED_RECORD_6_20261016.json` | verify_inputs 聚合 boolean 缺陷（sealed 证据 dict 被计为失败，写出一份 pass=false 的"假失败"回执，已在该站点内保留并说明） |

每一站点均附关键产物 SHA 清单与迁移说明；无任何产物被覆盖或删除。

## 6. 未启动正式声明

**未运行任何正式 5313 评分**；未启动云主机、未产生任何付费；未减 batch/换精度/新增阈值；未上传任何平台内容；GPU 仅用于锚点（已退出，当前占用回落桌面基线）。正式评分必须等 R 签署 `release/G0_F_official_20261016.json`。

## 7. G0 unsigned 草案（交 R）

- 路径：`release/G0_draft_unsigned_20261016.json`，SHA `29cba9a22f9b557a1380317ae474add8a5f2d3a8bfbf490785f3d88e6b754b03`，status `UNSIGNED_DRAFT_BY_EXECUTOR`。
- 草案内含：全部身份绑定（协议 file+object、pack 逻辑、members、视觉桥、环境、源码绑定）、anchor 证据（a31/b17 比较与门）、批准建议（worker_batch 16、禁自动回退）、15 个证据文件清单（含 SHA）。
- **R 签署要求**（由 R 独立复核后写入 `release/G0_F_official_20261016.json`）：`scope=f_official_score_reuse_20261016_G0_release`、`reviewer.independent=true`＋id＋时间、`pass=true`、`draft_unsigned_sha256` 绑定上述草案 SHA、bindings 与 anchor.evidence 一致。执行方不填 pass、不自签。

## 8. R 签后流程（本地、零付费）

`score --g0 <签署件> --device 0`（33 片，身份绑定复用/失败保全）→ `merge`（5313 行，普通 sum/3、等权融合、唯一阈值 `0.15372359783699113` 不变）→ `derive`（严格 JSON＋对全部已交候选去重＋条件收益筛除）→ `accept --independent`（独立全量复算＋负例电池）→ `review --stage g1`（unsigned G1 草案）→ 等 R 签 G1 → `package`（CPU 只读组包）→ 用户上传（执行方不代传）。当前最高 V_AND 0.5973 保全；F_official 技术通过后是否占提交名额由 R/用户判断。

---

*报告由执行方生成于 2026-10-16；全部数字均可在上述运行目录内按 SHA 复核。*
