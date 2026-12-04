# Indoor v2 发布事实报告（2026-08-10）

## 结论

Indoor v2 已原子发布到：

`F:/AI/fire_project/datasets/indoor_v2_20260810`

旧 `indoor_clean_train` / `indoor_domain_holdout` 仍是 rejected v1，未覆盖、未删除、未改名。

## 事实

| 项目 | 结果 |
|---|---:|
| 原始图片 | 5000 |
| accepted canonical | 4082 |
| duplicate_confirmed | 892 |
| quarantine | 26 |
| train | 3210（1791 fire / 1419 smoke-only） |
| holdout | 872（503 fire / 369 smoke-only） |
| fire bbox 几何裁剪 | 9 |
| ledger pending | 0 |
| OpenFire 引用 | 0 |
| D-Fire 状态 | `not_available` |

26 张隔离由三类组成：用户无法判断的过曝/烟雾场景及其视觉同分量、Agent 确认存在火焰但原 smoke-only 标签没有 fire bbox 的场景及其同分量、视觉近似但 fire/smoke 标签冲突的分量。未强行修标。

## 重复与身份策略

- 单独 source stem 会发生撞名，不能直接代表唯一来源。
- 同 stem 内先按 pHash/dHash 视觉关系拆分；视觉同分量只保留一个 deterministic canonical。
- 不同 stem 的感知哈希接近不自动删除，只用于约束整个 component 落在同一 split。
- 36 条官方池候选全部是 dHash 假阳性；并排图显示 Indoor 与官方图片明显不同。exact SHA 和 DCT pHash 命中为 0。

## 验收

| 检查 | 结果 |
|---|---|
| source stem train/holdout 交集 | 0 |
| SHA-256 train/holdout 交集 | 0 |
| pHash `<=4` 跨 split 对 | 0 |
| dHash `<=4` 跨 split 对 | 0 |
| train manifest/images/labels | 3210 / 3210 / 3210 |
| holdout manifest/images/labels | 872 / 872 / 872 |
| staging 残留 | 0 |
| Ultralytics `check_det_dataset` | 通过，`nc=1, names={0: fire}` |
| 相关测试 | 94 passed |

哈希：

- train manifest：`026776f41fcae0fa156255dc36c18f3f558da2ce4d930127ae41d3bc5a10c5c0`
- holdout manifest：`4300796d79ccbe99c2c8854ff57d82dbabe3d94ad46f7b0300cb8d4fa8a10f8c`
- review ledger：`e7f997946c8038ad1e583d99adb6dc28ebf50cc20418188a179dc3f24674a454`

## 决定与推断

- **用户决定**：最后 7 张低清/过曝疑难图全部 quarantine。
- **Agent 视觉决定**：91 张 tiny-fire 图的框总体对应可见火焰；36 条跨语料 dHash 命中为假阳性。
- **工程推断**：不同 stem 的单一感知哈希接近不足以证明同源，因此只约束 split，不作为删除依据。

## 尚未验证

- D-Fire 未配置，报告显式记为 `not_available`。
- v2 尚未用于 GPU 训练，不能声称它能提升 F1。
- A-R5 受控覆盖导出树已通过测试、模型哈希和 lineage 验证，但必要文件尚未全部进入 Git；纯 `git archive HEAD` 复演仍待完成，因此 Phase A-R 仍不是 8/8。
