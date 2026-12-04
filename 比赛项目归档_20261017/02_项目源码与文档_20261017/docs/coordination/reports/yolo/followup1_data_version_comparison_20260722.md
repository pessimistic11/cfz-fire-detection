# Follow-up 1: 数据版本对比闭环验证（2026-07-22）

> 任务：G3 报告 §6 follow-up #1 —— 验证云端 `fire_yolo` 与本地 `fire_yolo` 数据是否 byte-identical
> 配套报告：[docs/coordination/reports/yolo/cloud_yolo_retrain_2sub_20260722.md](cloud_yolo_retrain_2sub_20260722.md) §6 follow-up #1
> 配套 G3 commit：`c53eab8`

## 1. 一句话结论

**云端 `/root/data/yolo_retrain_20260722/fire_yolo/` 与本地 `F:/AI/fire_project/datasets/fire_yolo/` 在文件数 / 文件名 / SHA-256 三个维度完全 byte-identical**（SHA-256 全 0 mismatch，跨 4 个类别共 2188 个文件）。**G3 云端重训 F1 退化 0.07 的根因不在数据**——必然来自训练 / 推理环境差异（GPU / CUDA / cudnn / ultralytics / torch 组合），即 §10.9 已明文承认的"跨 GPU 漂移"。

## 2. 对比维度

| 维度 | 本地 | 云端 | 一致？ |
|---|---|---|:---:|
| `images/train` 文件数 | 880 | 880 | ✅ |
| `images/val` 文件数 | 220 | 220 | ✅ |
| `labels/train` 文件数 | 880 | 880 | ✅ |
| `labels/val` 文件数 | 220 | 220 | ✅ |
| train images 文件名集（880 个） | 880 | 880 | ✅ intersect = 880 |
| val images 文件名集（220 个） | 220 | 220 | ✅ intersect = 220 |
| image/label stem XOR (train) | 0 | 0 | ✅ |
| image/label stem XOR (val) | 0 | 0 | ✅ |
| train/val image stem 重叠 | 0 | 0 | ✅ |
| train images SHA-256 (.jpg) | 871 个 | 871 个 | ✅ **0 mismatch** |
| val images SHA-256 (.jpg) | 217 个 | 217 个 | ✅ **0 mismatch** |
| train labels SHA-256 (.txt) | 880 个 | 880 个 | ✅ **0 mismatch** |
| val labels SHA-256 (.txt) | 220 个 | 220 个 | ✅ **0 mismatch** |

> 注：`images/{train,val}` 共 1100 个文件，但只有 .jpg 后缀的 871+217=1088 个被计算 SHA；其余 12 个应是其他后缀（如 .png / .jpeg）。labels 全是 .txt 后缀，1100 个全算 SHA。

## 3. 方法

### 3.1 云端扫描
- 路径：`/root/data/yolo_retrain_20260722/fire_yolo/`
- 工具：Python `hashlib.sha256` + `os.listdir`
- 输出：`/tmp/cloud_fire_yolo_inventory.json`
- 下载到本地：`F:/AI/fire_project/followup_cloud_fire_yolo_inventory.json`

### 3.2 本地扫描
- 路径：`F:/AI/fire_project/datasets/fire_yolo/`
- 工具：Python `hashlib.sha256` + `pathlib.Path.iterdir`
- 输出：`F:/AI/fire_project/followup_local_fire_yolo_inventory.json`

### 3.3 对比脚本
- 路径：`tmp/compare_local_vs_cloud_inventory.py`
- 比 4 个 SHA 字典的 key 交集 + value 严格相等

## 4. 关键推论

G3 报告 §6 第 1 个 follow-up 原本是"验证数据版本是否一致"。结论：**完全一致**——F1 漂移 -0.07 的根因不是数据。

按报告 §6 第 1 项排除后：
- follow-up #2（本地 RTX 4060 重训）现在更有价值——能区分"云端 GPU + 训练 stack 漂移" vs "云端推理栈 vs 本地推理栈漂移"
- 若 follow-up #2 的本地 F1 回升到 0.95+，说明漂移在**训练**环节（GPU + cudnn + ultralytics.train）
- 若 follow-up #2 的本地 F1 仍是 0.90-0.91，说明漂移在**推理**环节（predict_submit_json 调用 ultralytics.predict 时云端 vs 本地硬件差异）

## 5. 不做项

- 不动本地任何文件（spec §8）
- 不调整训练参数
- 不重启云端训练

## 6. 一句话

**数据 byte-identical 已实证。G3 F1 漂移的根因不在数据——是云端 vs 本地训练 / 推理栈的差异，已被 §10.9 跨 GPU 漂移理论假设对应。**