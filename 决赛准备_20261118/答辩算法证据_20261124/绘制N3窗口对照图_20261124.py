"""Render the two direction-changing cases from the measured N3 window comparison."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
INPUT = HERE / "N3全触发集窗口对照实跑_20261124.json"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({"font.family": "Microsoft YaHei", "svg.fonttype": "none"})
SEED_COLORS = ["#FFBE63", "#70DBF5", "#F59CE0"]
THRESHOLD = 0.25


def plot_case(axis, case, arm):
    path = Path(case["image_path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["image_sha256"]:
        raise ValueError(f"Image hash mismatch: {path.name}")
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    x1, y1, x2, y2 = case["highest_view_box"]
    cropped = arm == "crop"
    if cropped:
        img = img.crop((x1, y1, x2, y2))
    axis.imshow(img, interpolation="nearest")
    if not cropped:
        axis.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                 edgecolor="#7BF4AF", linewidth=1.4, linestyle="--"))
    dx, dy = (x1, y1) if cropped else (0, 0)
    for color, seed in zip(SEED_COLORS, case[arm]["seeds"], strict=True):
        for box in seed["boxes"]:
            if box["conf"] < THRESHOLD:
                continue
            left, top, right, bottom = box["xyxy"]
            axis.add_patch(Rectangle((left - dx, top - dy), right - left, bottom - top,
                                     fill=False, edgecolor=color, linewidth=1.2))
    axis.set_xlim(-0.5, img.width - 0.5)
    axis.set_ylim(img.height - 0.5, -0.5)
    axis.set_axis_off()


def main():
    data = json.loads(INPUT.read_text(encoding="utf-8"))["cases"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.0), facecolor="#0D2935")
    fig.subplots_adjust(left=0.055, right=0.945, bottom=0.10, top=0.79, hspace=0.36, wspace=0.12)
    fig.text(0.055, 0.93, "同一窗口规则，改变了两种相反的告警", fontsize=24,
             color="#F4F9FA", weight="bold")
    fig.text(0.056, 0.877, "仅改变 N3 的输入范围，三份权重与出框门槛保持一致",
             fontsize=13, color="#ACCCD5")
    case_titles = {
        "D724": ["D724 过曝路灯｜整图误恢复", "D724｜窗口复跑后正确撤回"],
        "C0034": ["C0034 灰度小火｜整图正确恢复", "C0034｜窗口复跑后漏救小火"],
    }
    for row, (case_id, titles) in enumerate(case_titles.items()):
        case = data[case_id]
        for col, arm in enumerate(("full", "crop")):
            axis = axes[row, col]
            plot_case(axis, case, arm)
            axis.set_title(titles[col], loc="left", pad=10,
                           color="#EED6A1" if row == col else "#F2F9FB",
                           fontsize=15, fontweight="bold")
            n = sum(v > 0 for v in case[arm]["eligible_per_seed"])
            pair = case[arm]["detail"].get("chosen")
            second = f"配对 IoU {pair['iou']:.3f}" if pair else "缺少合格配对"
            axis.text(0.01, -0.08, f"合格出框种子 {n}/3 · {second}", transform=axis.transAxes,
                      fontsize=11, color="#B8DCE3", va="top")
    fig.text(0.054, 0.032, "绿虚框为主模型最高分窗口。彩色框为置信度达到 0.25 的 N3 输出，颜色区分种子。",
             fontsize=11, color="#B8DCE3")
    fig.savefig(HERE / "N3窗口对照_路灯与小火_20261124.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
