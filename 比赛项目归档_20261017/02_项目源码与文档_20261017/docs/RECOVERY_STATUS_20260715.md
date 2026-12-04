# 项目恢复状态 - 2026-07-15

## 已修复内容

- 将 C 盘工作区恢复为轻量级源码、文档、配置和测试目录。
- 确认 F 盘仍是数据集、运行记录和适配器等大型产物的存储根目录。
- 将 `configs/validation_sets.yaml` 修复为有效的 YAML 文件。
- 修复 `configs/candidates_val.yaml` 的文件头注释，使其能够正常解析为 YAML。
- 修复盲测池的数据划分映射：`blind_val_v1_dev` 对应清单中的 `dev`，
  `blind_val_v1_lockbox` 对应 `lockbox`。
- 修复 `triggered_slice` 评估，确保报告指标与 CSV 导出使用相同的最终预测逻辑。
- 新增 `tests/test_evaluate_blind_image_level.py`。
- 新增 `scripts/run_unit_tests.py`，用于未安装 pytest 时执行低依赖测试。
- 清理重建缓存及重复的 `docs/docs/` 残留目录。
- 发现损坏且为空的 `.git` 目录后，重新初始化 Git 仓库。

## 已完成验证

- `python scripts/run_unit_tests.py`：44 项测试全部通过。
- `configs/validation_sets.yaml` 与 `configs/candidates_val.yaml` 均可通过
  `yaml.safe_load` 正常加载。
- `scripts/*.py` 与 `tests/*.py` 的 Python 语法扫描通过。

## 阶段 0 后续工作已完成

- 恢复 7 份历史引用过的冻结候选快照，并明确记录重建来源。
- 重建 `configs/MODEL_FLEET.yaml`，登记 24 个现存模型或推理产物。
- 新增 `scripts/audit_project_artifacts.py`，并生成 SHA256 产物清单；必需项错误为 0。
- 恢复历史 220 张图像验证集的图像级元数据。
- 统一盲测评估器新增读取已保存 VLM 预测的能力，并在开发集上复现
  `qwen2vl_p0_tiling_or` 的 F1 0.9185。
- 低依赖测试套件扩充至 54 项，全部通过。

## 已知风险

- 项目依据对话记录与 F 盘产物重建，部分历史文档可能仍不完整。
- `stress_blind_v1` 目前仍只是空目录框架，不能当作真实验证集使用。
- 当前默认 Python 环境未安装 pytest；在目标环境恢复前请使用
  `scripts/run_unit_tests.py`。
- 大型产物必须留在 `F:/AI/fire_project`，不得提交到 Git。

## 后续任务

1. 使用危险非火焰样本和小火样本建立真实的 `stress_blind_v1`。
2. 每个候选方案在进行新的盲测或压力测试前必须先冻结配置。
3. 使用统一报告格式评估 YOLO 与 VLM 候选方案。
4. 审核后提交源码、文档、配置和测试变更。
