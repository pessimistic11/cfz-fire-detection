"""Draw the frozen CFZ opening overview. Outputs are 16:9 vector and raster."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": "Microsoft YaHei", "svg.fonttype": "path",
                     "axes.unicode_minus": False})

NAVY = "#102E3C"
INK = "#143846"
PAPER = "#F0F6F7"
WHITE = "#FAFDFD"
TEAL = "#216E76"
DARK_TEAL = "#19515C"
MUTED = "#3D6070"
BORDER = "#C2D4D9"
GOLD = "#D9B87C"
DIM_GOLD = "#8C6A36"
BRANCH = "#6C8C97"

fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1920)
ax.set_ylim(1080, 0)
ax.axis("off")


def box(x, y, w, h, color, edge="none", radius=0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                               linewidth=1, edgecolor=edge, facecolor=color, zorder=z))


def text(x, y, value, size, color=INK, weight="normal", align="left", z=7):
    ax.text(x, y, value, ha=align, va="center", fontsize=size,
            color=color, fontweight=weight, zorder=z)


def connector(x1, y1, x2, y2, color=BRANCH, dashed=False, arrow=True, z=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if arrow else "-",
                                color=color, linewidth=1.6, mutation_scale=12,
                                shrinkA=0, shrinkB=0, linestyle="--" if dashed else "-", zorder=z))


def training_card(x, w, title, body, model=False):
    background = DARK_TEAL if model else WHITE
    box(x, 254, w, 173, "#DDE9EC", radius=9)
    box(x, 248, w, 173, background, DARK_TEAL if model else BORDER, radius=9, z=2)
    ax.add_patch(Rectangle((x, 266), 4, 133, facecolor=GOLD if model else TEAL, zorder=3))
    text(x + 26, 287, title, 21, WHITE if model else INK, "bold")
    for i, line in enumerate(body):
        text(x + 27, 343 + 36 * i, line, 15, "#E1F0F0" if model else MUTED)


def inference_card(x, w, title, body, header):
    box(x, 590, w, 205, "#DFE9EB", radius=9)
    box(x, 583, w, 205, WHITE, BORDER, radius=9, z=2)
    ax.add_patch(Polygon([(x, 583), (x + w - 15, 583), (x + w, 637), (x, 637)],
                         facecolor=header, edgecolor="none", zorder=4))
    text(x + 17, 610, title, 18, WHITE, "bold")
    for i, line in enumerate(body):
        text(x + 17, 663 + 42 * i, line, 13.6, INK if i == 0 else MUTED,
             "bold" if i == 0 else "normal")


def badge(cx, y, word, kind, w=148):
    fill, edge, fg = ("#DBEFEA", "#A3CABE", "#155850") if kind else ("#E6EBED", "#C3D0D4", "#3B5460")
    box(cx - w / 2, y, w, 53, fill, edge, radius=6, z=4)
    text(cx, y + 26, word, 14, fg, "bold", "center")


def branch(cx, phrase, outcome, kind):
    connector(cx, 789, cx, 823)
    text(cx, 846, phrase, 13, MUTED, align="center")
    connector(cx, 865, cx, 886)
    badge(cx, 889, outcome, kind)


ax.add_patch(Rectangle((0, 0), 1920, 171, facecolor=NAVY, zorder=1))
ax.add_patch(Rectangle((0, 169), 1920, 3, facecolor=GOLD, zorder=2))
ax.add_patch(Rectangle((77, 56), 6, 75, facecolor=GOLD, zorder=3))
text(101, 79, "监控火情识别 · 方法总览", 34, WHITE, "bold")
text(102, 130, "从局部学习火焰特征，到复核高亮误报和恢复误撤告警", 16, "#C6DFE3")

text(78, 214, "模型训练", 20, INK, "bold")
ax.add_patch(Rectangle((238, 214), 1607, 1.3, facecolor=BORDER, zorder=2))
training_card(78, 365, "官方训练标注", ("1,100 张图像", "1,445 个火焰框"))
training_card(512, 658, "多视图分类＋火框辅助", ("最高分视图承接图像级分类损失", "有火图的火框裁剪提供局部正样本"))
training_card(1238, 607, "V_official 视觉模型",
              ("SigLIP 2 ViT-B/16＋单输出线性头", "微调最后两个视觉块和分类头"), model=True)
connector(446, 334, 506, 334, color=TEAL)
connector(1173, 334, 1232, 334, color=TEAL)

connector(1541, 423, 1541, 469, color=TEAL, dashed=True, arrow=False)
connector(1541, 469, 431, 469, color=TEAL, dashed=True, arrow=False)
connector(431, 469, 431, 578, color=TEAL, dashed=True)
box(832, 446, 320, 47, PAPER, radius=3, z=4)
text(992, 469, "固定视觉权重", 14, TEAL, "bold", "center")
text(78, 541, "单帧推理", 20, INK, "bold")
ax.add_patch(Rectangle((238, 540), 152, 1.3, facecolor=BORDER, zorder=2))
ax.add_patch(Rectangle((470, 540), 1375, 1.3, facecolor=BORDER, zorder=2))

box(78, 641, 151, 98, "#DFECF0", "#BDCFCF", radius=10, z=2)
text(153.5, 690, "监控原图", 17, INK, "bold", "center")
inference_card(270, 322, "视觉初判", ("1 整图＋4＋16 局部", "取最大 logit 后做 sigmoid",
                                  "保留原最高分窗口"), DARK_TEAL)
inference_card(663, 326, "A1 高光复判", ("高分近灰图压低高光", "同一模型重算 21 视图",
                                      "未触发则继续查光源"), TEAL)
inference_card(1062, 319, "光源复判", ("Grounding DINO Tiny", "定位灯、车灯、窗等光源",
                                    "按亮区匹配规则复核"), DARK_TEAL)
inference_card(1491, 354, "C 火焰空间保护", ("3 份 YOLO11n 权重", "至少两份给出一致火焰框",
                                          "框中心在原最高分窗口内"), TEAL)
connector(232, 690, 265, 690)
connector(596, 690, 658, 690, color=TEAL)
text(627, 667, "≥0.55", 11.5, TEAL, "bold", "center")
connector(993, 690, 1057, 690, color=TEAL)
text(1026, 667, "继续", 11.5, TEAL, "bold", "center")
connector(1385, 690, 1486, 690, color=TEAL)
text(1436, 667, "光源撤回", 11.5, TEAL, "bold", "center")

branch(431, "原分 < 0.55", "无火 0", False)
branch(826, "复评分 < 0.55", "撤回 0", False)
branch(1221, "光源规则保留", "有火 1", True)

mid = 1668
connector(mid, 789, mid, 811, arrow=False)
connector(1571, 811, 1764, 811, arrow=False)
for x, label, output, positive in [(1571, "通过", "恢复 1", True), (1764, "未通过", "无火 0", False)]:
    connector(x, 811, x, 826)
    text(x, 846, label, 13, MUTED, align="center")
    connector(x, 865, x, 886)
    badge(x, 889, output, positive)

ax.add_patch(Rectangle((77, 988), 1768, 1.2, facecolor=BORDER, zorder=2))
ax.add_patch(Rectangle((78, 1011), 7, 26, facecolor=GOLD, zorder=2))
text(100, 1024, "官方火焰框仅用于训练监督。推理输入为单张监控图像。", 14.5, MUTED)

fig.savefig(HERE / "CFZ答辩开场_架构总览_20261125.png", dpi=180)
fig.savefig(HERE / "CFZ答辩开场_架构总览_20261125.svg")
plt.close(fig)
