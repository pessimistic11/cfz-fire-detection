# Qwen mixed pilot 云端就绪事实报告（2026-08-13）

## 结论

Qwen `mixed_pilot_v1` 的云前准备已完成，可以上传云主机执行 20-step 双路冒烟。整个项目计划约完成 70%；剩余工作主要是云端双 seed 训练、门槛裁决、Phase E 和最终统一模型选择。

## 冻结训练成员

| 项目 | 数量 |
|---|---:|
| 官方 train | 880（691 fire / 189 no-fire） |
| Indoor v2 train | 512（384 fire / 128 smoke-only） |
| 合计 | 1392 |
| 正例率 | 0.772270 |
| seed | 20260721 / 20260722 |

manifest SHA-256 为 `ca9665610e773a6f61e99a42dae8bf94b9bafce0b74592813e1a0f4ac1645946`。本地多源预检结果为 `blocking=false`、`records_ok=1392`、`errors_total=0`。

## 最终上传包

- 路径：`F:/AI/fire_project/cloud_upload/qwen_mixed_pilot_v1_20260813_ready3.zip`
- 字节数：`524009843`
- SHA-256：`9023eb274234a32940d585b3b3e688b7bff77dd4f74f32a18e67879c79bb6c2d`
- ZIP 成员：1734
- 图片：官方 train 880、官方 dev 220、选定 Indoor 512

`scripts/verify_cloud_qwen_mixed_bundle.py` 已确认 ZIP CRC 正常、无重复成员，1392 条训练记录和 220 条 dev 记录均能逐条映射到包内图片，两份 shell 使用 LF 且 shebang 合法。嵌入 runner 已主动创建 `/root/runs`，不会依赖云机预存目录。

## 本地终验

| 检查 | 结果 |
|---|---|
| pytest | 904 passed, 9 skipped |
| YOLO repro | 40/40 OK |
| Qwen multi-source precheck | 1392/1392，0 errors |
| lineage reviewer | OK |
| lineage verify-output | exit 0 |
| git diff --check | exit 0 |

## 尚未验证

- Windows 本机没有可用的原生 Bash；shell 的 `bash -n` 必须在云端解压后执行。
- 基础模型 `/root/hf_cache/qwen2vl_2b`、Python 3.13 环境和实际 GPU 状态必须在云端预检。
- 尚未上传、启动或产生任何云端训练结果。

服务器操作严格按 `docs/coordination/archive/cloud/CLOUD_TRAINING_READY_CHECKLIST_20260813.md` 执行。正式训练只能在双路 20-step 冒烟满足显存、吞吐和温度门槛后启动。
