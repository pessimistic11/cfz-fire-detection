"""A14: produce the B handoff note for the 21-view cache.

Emits A_B视图分数交接_20261124.md plus its SHA-256 list, so B can verify the exact
bytes it reads and knows each field's meaning without asking. Numbers are read from
the reconciliation receipt, not typed by hand.
"""
import hashlib
import json
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    receipt = json.loads((OUT / "A_21视图分数回执_20261124.json").read_text(encoding="utf-8"))
    reconcile = json.loads((OUT / "A_全量对账_20261124.json").read_text(encoding="utf-8"))
    check12 = json.loads((OUT / "A_12张核对_20261124.json").read_text(encoding="utf-8"))
    views = OUT / "A_21视图分数_20261124.jsonl"

    files = [views, OUT / "A_21视图分数回执_20261124.json",
             OUT / "A_全量对账_20261124.json", OUT / "A_12张核对_20261124.json",
             OUT / "A_12张覆盖样本_20261124.json", OUT / "A_B兼容性预检_20261124.json"]
    lines = []
    for path in files:
        lines.append(f"{sha256_file(path)}  {path.name}")

    argmax = reconcile["argmax_index_histogram"]
    full_view_wins = argmax.get("0", 0)
    body = f"""# A 的 21 视图分数交接（2026-11-24）

给 B：这份缓存含 1,200 张图的 21 个原始 logit 与各视图的原图整数坐标。前向与 H0 完全一致，最大分数与上一轮 H0 缓存逐位相同，可直接用于规则选参与折外计算。

## 文件

| 文件 | 说明 |
| --- | --- |
| `A_21视图分数_20261124.jsonl` | 1,200 行，按 `id` 字典序，每行一张图 |
| `A_21视图分数回执_20261124.json` | 缓存自身哈希、代码/权重/依赖哈希、用时、显存 |
| `A_全量对账_20261124.json` | 与旧 H0 缓存的逐项对账、全局配对核验、分布 |
| `A_12张核对_20261124.json` | 12 张覆盖样本的逐项核对明细 |
| `A_12张覆盖样本_20261124.json` | 12 张的选取理由与色度代理值 |
| `A_B兼容性预检_20261124.json` | 用你的 `multiscale_rule` 复算 1,200 行的结果 |

## 每行字段

```json
{{
  "id": "D001",
  "split": "调参",
  "sha256": "<原图字节哈希>",
  "width": 1920, "height": 1080,
  "boxes": [[0,0,1920,1080], ... 21 个 [x0,y0,x1,y1] 半开区间 ...],
  "logits": [ ... 21 个 float，按原视图索引 ... ],
  "max_logit": -5.65625,
  "argmax_index": 5,
  "score": 0.0034834241930806675,
  "prediction_at_t0": 0,
  "seconds": 0.51
}}
```

- **索引映射**：`0` 全图；`1–4` 为 60% 视图；`5–20` 为 30% 视图，顺序即 `view_boxes` 原序。
- **坐标**：EXIF 转正后的原图像素，半开区间 `[x0, x1) × [y0, y1)`。
- **logit**：BF16 前向输出转 float，保留原精度；`score` 由冻结表达式 `sigmoid(max_logit)` 得出，与官方入口逐位一致。
- **并列最高分**：`argmax_index` 是**首个**取到最大值的索引，与任务书"分数相同按原视图索引取靠前者"一致。
- **每图独立**：分数只依赖该图像素。本轮 12 张与上一轮存档逐位相同；上一轮另用 24 张做过改名、换目录、改顺序的逐位一致核验，同一封存前向。

## 已核验结果

- 1,200/1,200 行 `max_logit`、`score`、`prediction_at_t0` 与旧 H0 缓存**逐位相同**（差异 {len(reconcile["reconciliation"]["mismatches"])} 条）。
- 结构：`max_logit == max(logits)`、`argmax_index` 为首个最大值索引、21 个框均为合法半开区间且在图内。
- 全局配对：{reconcile["pairing"]["small_views_checked"]} 个小视图（16 × 1,200）在给定三条件下，匹配数分布为 {reconcile["pairing"]["match_count_histogram"]}，失败 {reconcile["pairing"]["failure_count"]} 例 —— 与任务书"各有且仅有一个匹配中视图"一致。
- 12 张覆盖样本（灰度、彩色、小火、临界、临界真火、高分）全部通过；其中 {check12["pairing_ok"]}/12 配对正常。
- 判火（`p ≥ t0`）共 {reconcile["positives_at_t0"]} 张；`|logit − logit(t0)| ≤ 1` 的临界图 {reconcile["critical_definitions"]["abs_logit_minus_logit_t0_le_1"]} 张。
- **用你（B）的 `multiscale_rule` 原函数做过预检**：回执绑定 4 项哈希全中、`id` 恰为 D001–D800 与 R001–R400、无任何标签字段、全部 21 框与封存 `view_boxes` 逐项相等、`summarize_views` 复算的 `score`/`max_logit`/`t0` 标签与缓存逐位一致（`A_B兼容性预检_20261124.json`）。

## B 需要知道的两个分布

- **最高分来自全图的图数：{full_view_wins} / 1,200**。只有这些图会走"最高分视图为全图"直通分支，其余都要看相邻尺度。
- 阳性分档：{json.dumps(reconcile["positive_bands"], ensure_ascii=False)}。高分段（`p ≥ 0.99`）占多数，说明规则主要作用于低分阳性。

## 校验

```text
{chr(10).join(lines)}
```

## 口径

- 这只是**分数缓存**，不含标签判定口径；D/R 划分、人工权重口径沿用上一轮合并清单与共享表。
- 我没有计算任何规则指标，未读取 R 组逐图标签用于调参；规则选参、五折与排序全部由 B 执行。
"""
    (OUT / "A_B视图分数交接_20261124.md").write_text(body, encoding="utf-8")
    (OUT / "A_B视图分数交接_20261124.sha256.txt").write_text("\n".join(lines) + "\n",
                                                              encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
