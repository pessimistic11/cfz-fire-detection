"""Render three attributed full-frame examples for the task-understanding slide."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "A_C跨场景验证_20261124"
DATA = BASE / "数据"
PROBE = BASE / "补样批次_02_20261124/数据/探查01"

font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
fig = plt.figure(figsize=(16, 9), facecolor="#F0F6F7")
page = fig.add_axes([0, 0, 1, 1])
page.set_axis_off()
navy, teal, gold = "#102E3C", "#195860", "#E4BF81"
page.add_patch(Rectangle((0, .838), 1, .162, facecolor=navy))
page.add_patch(Rectangle((0, .836), 1, .002, facecolor=gold))
page.add_patch(Rectangle((.044, .877), .004, .076, facecolor=gold))
fig.text(.062, .923, "赛题理解 · 单帧里，亮点意味着什么", color="#FAFDFD",
         size=29, weight="bold", va="center")
fig.text(.063, .874, "小火可能只占几个像素，强光和真实火焰都可能表现为白亮区域。",
         color="#CADFE5", size=15, va="center")


def read_member(manifest, member):
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["image_id"] == member:
                return row
    raise KeyError(member)


author = json.loads((BASE / "C/诊断暂存35_01/C_R1作者框对照_20261124.json").read_text(encoding="utf-8"))
coords = next(item for item in author["images"] if item["image_id"] == "T004")["author_boxes_xyxy"][0]
cards = [
    (DATA, "T004", "微小火焰", ("火点在画面里只占很小区域", "整图缩放后容易丢失细节"),
     "FLAME-T · T004 · 作者火框约占画面 0.072%", coords),
    (DATA, "T027", "近红外夜视强光", ("暗背景中的灯光形成白斑", "亮区内部的形状和纹理难辨"),
     "NIRPed · T027 · 车载近红外成像示例", [785, 0, 886, 46]),
    (PROBE, "P201", "白热热像中的真火", ("亮点也可能来自真实火焰", "亮度本身难以区分火与灯"),
     "TF-1770 · P201 · 白热热像", [283, 283, 335, 326]),
]

for i, (folder, member, title, lines, source, region) in enumerate(cards):
    x = .043 + i * .309
    w = .296
    page.add_patch(FancyBboxPatch((x, .266), w, .516, boxstyle="round,pad=0,rounding_size=.008",
                                  linewidth=1.1, facecolor="#FAFDFD", edgecolor="#BBCED3"))
    page.add_patch(Rectangle((x, .733), w, .049, color=teal if i != 1 else "#234F60"))
    fig.text(x + .015, .756, title, size=17, weight="bold", color="#FAFDFD", va="center")

    row = read_member(folder / "manifest_blind_20261124.jsonl", member)
    path = folder / row["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Source SHA mismatch for {member}")
    with Image.open(path) as source_image:
        img = ImageOps.exif_transpose(source_image).convert("RGB")

    frame = fig.add_axes([x + .012, .425, w - .024, .285])
    frame.set_facecolor("#172C35")
    frame.set_xticks([])
    frame.set_yticks([])
    for edge in frame.spines.values():
        edge.set_visible(False)
    aspect = ((w - .024) * 16) / (.285 * 9)
    wanted_w, wanted_h = max(img.width, img.height * aspect), max(img.height, img.width / aspect)
    dx, dy = (wanted_w - img.width) / 2, (wanted_h - img.height) / 2
    frame.imshow(img, interpolation="nearest")
    frame.set_xlim(-dx - .5, img.width + dx - .5)
    frame.set_ylim(img.height + dy - .5, -dy - .5)
    left, top, right, bottom = region
    radius = max((right - left) * .60, (bottom - top) * .60, img.width * .045)
    frame.add_patch(Circle(((left + right) / 2, (top + bottom) / 2), radius,
                           fill=False, edgecolor=gold, linewidth=1.45))

    for j, line in enumerate(lines):
        fig.text(x + .015, .38 - j * .039, line, size=14, color=navy, va="center",
                 weight="bold" if j == 0 else "normal")
    fig.text(x + .015, .291, source, size=9.2, color="#42616E", va="center")

page.add_patch(Rectangle((.043, .130), .914, .084, facecolor="#DBEAED", edgecolor="#BACECE", linewidth=.65))
page.add_patch(Rectangle((.043, .130), .004, .084, facecolor="#BC934F"))
fig.text(.057, .173, "单帧只有当前画面。算法要找出微小火焰，也要判断强光亮斑能否由光源解释。",
         size=16, color=navy, weight="bold", va="center")
fig.text(.045, .067, "浅金圈为讲解标记。图片保持原色与整帧内容。",
         size=10.5, color="#42616E", va="center")
fig.savefig(HERE / "CFZ开场_三类画面与识别难点_20261125.png", dpi=180)
