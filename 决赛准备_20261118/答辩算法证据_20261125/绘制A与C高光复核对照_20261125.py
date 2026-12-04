"""Plot paired score evidence directly from the checked experiment receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
a = json.loads((HERE / "A_同平均亮度对照_20261125.json").read_text(encoding="utf-8"))
c = json.loads((HERE / "C_压光后空间保护对照_20261125.json").read_text(encoding="utf-8"))
d424 = next(row for row in a["cases"] if row["id"] == "D424")
d724 = c["cases"]["D724"]
originals = json.loads((HERE.parent / "答辩算法证据_20261124/N3全触发集窗口对照实跑_20261124.json")
                       .read_text(encoding="utf-8"))
d724_original = originals["cases"]["D724"]["full"]

font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), facecolor="#F3F8F9")
fig.subplots_adjust(left=.08, right=.95, top=.725, bottom=.21, wspace=.23)
navy, teal, amber = "#163847", "#196B73", "#A65A32"
fig.text(.06, .91, "压低高光后，图像分数和检测框怎样变化", fontsize=24, weight="bold", color=navy)
fig.text(.06, .845, "D424 历史眩光  ·  D724 过曝路灯", fontsize=12, color="#416470")

left, right = axes
labels = ["原图", "同均值变暗", "仅压高光"]
scores = [d424[key]["score"] for key in ("raw", "equal_mean_control", "a1_transform")]
bars = left.bar(labels, scores, width=.56, color=[navy, "#73949D", teal], zorder=2)
left.bar_label(bars, fmt="%.3f", padding=4, fontsize=12, color=navy)
left.set_title("D424 · 视觉模型图像分数", loc="left", size=15, color=navy, weight="bold")
left.axhline(.55, color=amber, linestyle="--", linewidth=1.4)
left.text(.97, .57, "告警阈值 0.55", transform=left.get_yaxis_transform(), ha="right",
          color=amber, fontsize=10)

raw = d724_original["max_conf_per_seed"]
treated = [max(box["conf"] for box in seed["boxes"]) for seed in d724["processed_seeds"]]
x = list(range(3))
width = .33
bars = right.bar([i - width / 2 for i in x], raw, width=width, color="#73949D", label="原图", zorder=2)
right.bar_label(bars, fmt="%.3f", padding=3, fontsize=10, color=navy)
bars = right.bar([i + width / 2 for i in x], treated, width=width, color=teal, label="压光图", zorder=2)
right.bar_label(bars, fmt="%.3f", padding=3, fontsize=10, color=navy)
right.set_title("D724 · 三个 N3 种子的最佳框", loc="left", size=15, color=navy, weight="bold")
right.set_xticks(x, ["种子 1", "种子 2", "种子 3"])
right.axhline(.25, color=amber, linestyle="--", linewidth=1.4)
right.text(.09, .265, "出框阈值 0.25", transform=right.get_yaxis_transform(), ha="left",
           color=amber, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
right.legend(loc="upper right", frameon=False, labelcolor=navy, fontsize=10)

for axis in axes:
    axis.set_facecolor("#FFFFFF")
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, .25, .5, .75, 1])
    axis.grid(axis="y", color="#D7E5E9", linewidth=.7, zorder=0)
    axis.tick_params(axis="both", length=0, labelsize=11, pad=8, colors="#365B65")
    for edge in ("left", "right", "top"):
        axis.spines[edge].set_visible(False)
    axis.spines["bottom"].set_color("#ABC4CC")

fig.text(.055, .065, "D424 两种处理的平均灰度差为 0.0046。D724 压光后只剩一个种子达到 0.25，无法形成恢复配对。",
         color="#416470", fontsize=11)
fig.savefig(HERE / "A与C高光复核对照_20261125.png", dpi=175)
