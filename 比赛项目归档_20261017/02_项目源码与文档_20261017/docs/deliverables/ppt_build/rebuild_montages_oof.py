# -*- coding: utf-8 -*-
# 用权威 OOF 分数统一重渲染全部图证蒙太奇（修复：选样/文案=OOF 口径，截图框=冻结管线重推理）
# 输出：覆盖 ppt_build 下 9 张蒙太奇 PNG + selection_oof_manifest.json（记录实测跨度）
import csv, json, os
from PIL import Image, ImageDraw, ImageFont

PB = os.path.dirname(os.path.abspath(__file__))
OOF_CSV = "F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv"
IMG_ROOTS = [
    "F:/AI/fire_project/datasets/fire_yolo/images/train",
    "F:/AI/fire_project/datasets/fire_yolo/images/val",
    "F:/AI/fire_project/datasets/fire_yolo_dfire_balanced_v1/images/train",
    "F:/AI/fire_project/datasets/fire_yolo_dfire_hardneg_v1/images/train",
]
T = 0.03267567345
SEEDS = ("seed20260721", "seed20260722", "seed20260723")
SEED_COLORS = [(34, 164, 93), (37, 99, 235), (217, 119, 6)]     # S21 green S22 blue S23 orange
RED = (180, 35, 42)      # B4232A TP
ORANGE = (232, 89, 12)   # E8590C FP
AMBER = (240, 162, 2)    # F0A202 suppressed TP / mid band
GREEN = (47, 158, 68)    # 2F9E44 suppressed FP
GREY = (154, 163, 175)   # 9AA3AF low band
CAP_H = 26               # caption strip height

# ---------- data ----------
oof = {}
for r in csv.DictReader(open(OOF_CSV, encoding="utf-8")):
    ss = [float(r[k]) for k in SEEDS]
    oof[r["file_name"]] = {
        "label": int(r["true_label"]), "ens": float(r["ensemble_score"]),
        "seeds": ss, "votes": sum(1 for s in ss if s >= T), "spread": max(ss) - min(ss),
    }
stage = {}
for f in ("stage_result.jsonl", "stage_result2.jsonl", "stage_result3.jsonl", "stage_result4.jsonl"):
    for l in open(os.path.join(PB, f), encoding="utf-8"):
        r = json.loads(l)
        stage.setdefault(r["file_name"], r)

def img_path(name):
    base = os.path.splitext(name)[0]
    for root in IMG_ROOTS:
        p = os.path.join(root, name)
        if os.path.exists(p):
            return p
        for f in os.listdir(root):
            if f.startswith(base + "."):
                return os.path.join(root, f)
    raise FileNotFoundError(name)

# ---------- selection ----------
m16tp = ["20250526_firesmoke_00805.jpg","20260116_fs_sjt_00903.jpg","20260116_fs_sjt_00119.jpg",
         "raw_fire_relabel_dp_20565.jpg","20260116_fs_sjt_00693.jpg","raw_fire_relabel_dp_20566.jpg",
         "20260320_sjt_fs_2110.jpg","raw_fire_relabel_dp_20354.jpg","20260116_fs_sjt_00166.jpg",
         "20260320_sjt_fs_1920.jpg"]
m16fp = ["raw_fire_relabel_dp_20662.jpg","20260116_fs_sjt_00739.jpg","20260116_fs_sjt_00560.jpg",
         "20250526_firesmoke_01208.jpg","20260116_fs_sjt_00974.jpg","raw_fire_relabel_dp_20681.jpg"]
M16 = set(m16tp + m16fp)
sel = json.load(open(os.path.join(PB, "sample_selection.json"), encoding="utf-8"))
GAL = set(sel["gal"])
detail_old = json.load(open(os.path.join(PB, "sample_selection_detail.json"), encoding="utf-8"))

def pick(candidates, k):
    return candidates[:k]

def bucket_select(pool, buckets, k, exclude):
    # pool: list of (name, sortkey); buckets: list of (lo, hi, n_take); then fill by sortkey desc
    taken = []
    for lo, hi, n in buckets:
        cand = sorted([x for x in pool if x[0] not in exclude and lo <= x[1] < hi],
                      key=lambda x: (-x[1], x[0]))
        for x in cand[:n]:
            taken.append(x[0]); exclude.add(x[0])
    if len(taken) < k:
        rest = sorted([x for x in pool if x[0] not in exclude], key=lambda x: (-x[1], x[0]))
        for x in rest[: k - len(taken)]:
            taken.append(x[0]); exclude.add(x[0])
    return taken[:k]

pos = [(n, d["ens"]) for n, d in oof.items() if d["label"] == 1]
neg = [(n, d["ens"]) for n, d in oof.items() if d["label"] == 0]

# 选样来自 select_oof_sets.py 的全量 OOF 分段结果（含新推理的框数据）
sets = json.load(open(os.path.join(PB, "oof_sets.json"), encoding="utf-8"))
wall_hi = sets["wall_hi"]["names"]
wall_lo = sets["wall_lo"]["names"]
fp_hi = sets["fp_hi"]["names"]
fp_lo = sets["fp_lo"]["names"]
dis = sets["dis"]["names"]
gal = sel["gal"]

# ---------- renderer ----------
FONT = "C:/Windows/Fonts/msyh.ttc"
def font(sz):
    return ImageFont.truetype(FONT, sz)

def draw_cell(cell, name, border, cap_text, fnt, seed_ids=("20260721","20260722","20260723")):
    w, h = cell.size
    src_path = img_path(name)
    im = Image.open(src_path).convert("RGB")
    sw, sh = im.size
    aw, ah = w - 8, h - CAP_H - 8
    scale = min(aw / sw, ah / sh)
    dw, dh = max(1, int(sw * scale)), max(1, int(sh * scale))
    ox, oy = (w - dw) // 2, (h - CAP_H - dh) // 2
    cell.paste(im.resize((dw, dh), Image.LANCZOS), (ox, oy))
    st = stage[name]
    bw, bh = st["width"], st["height"]
    colors = {f"global_seed{s}": SEED_COLORS[i] for i, s in enumerate(seed_ids)}
    d = ImageDraw.Draw(cell)
    boxes = st["global_boxes"]
    for i, seed in enumerate(seed_ids):
        blist = boxes[i] if i < len(boxes) else []
        top = sorted(blist, key=lambda b: -b["confidence"])[:2]
        for b in top:
            x1, y1, x2, y2 = b["xyxy"]
            px1 = ox + x1 / bw * dw; py1 = oy + y1 / bh * dh
            px2 = ox + x2 / bw * dw; py2 = oy + y2 / bh * dh
            c = colors.get(b["source"], SEED_COLORS[i])
            d.rectangle([px1, py1, px2, py2], outline=c, width=2)
            lab = f"S{seed[-2:]} {b['confidence']:.2f}"
            d.text((px1 + 1, max(0, py1 - 14)), lab, font=font(11), fill=c)
    d.rectangle([0, 0, w - 1, h - 1], outline=border, width=4)
    tw = d.textlength(cap_text, font=fnt)
    assert tw <= w - 4, f"caption overflow: {cap_text!r} {tw:.0f}>{w-4}"
    d.text(((w - tw) / 2, h - CAP_H + 2), cap_text, font=fnt, fill=(31, 41, 55))

def render(cols, rows, W, H, items, out_name, fnt_sz=15):
    # items: list of (name, border_rgb, cap_text)
    cw, ch = W // cols, H // rows
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    fnt = font(fnt_sz)
    for idx, (name, border, cap) in enumerate(items):
        r, c = divmod(idx, cols)
        cell = Image.new("RGB", (cw, ch), (250, 250, 248))
        draw_cell(cell, name, border, cap, fnt)
        canvas.paste(cell, (c * cw, r * ch))
    canvas.save(os.path.join(PB, out_name))
    print("rendered", out_name, f"{len(items)} cells")

def fmt(n):
    # 0.10 阈值附近的分数用 5 位小数，避免 0.09996 显示成 0.100 造成"0.100 被0.10抑制"的歧义
    return f"{oof[n]['ens']:.5f}" if oof[n]["ens"] < 0.12 else f"{oof[n]['ens']:.3f}"

def cap_fire(n, prefix=""):
    d = oof[n]
    return f"{prefix}{fmt(n)} → 有火 {d['votes']}/3"
def cap_fp(n, prefix=""):
    d = oof[n]
    return f"{prefix}{fmt(n)} → 误报 {d['votes']}/3"
def cap_off(n):
    return f"{fmt(n)} → 无火（已抑制）"

# ---------- montage16 trio (same 16 images, OOF captions + OOF threshold behavior) ----------
items00, items55, items10 = [], [], []
for n in m16tp:
    items00.append((n, RED, cap_fire(n)))
    items10.append((n, RED, cap_fire(n)))
    items55.append((n, RED if oof[n]["ens"] >= 0.55 else AMBER,
                    cap_fire(n) if oof[n]["ens"] >= 0.55 else cap_off(n)))
for n in m16fp:
    items00.append((n, ORANGE, cap_fp(n)))
    items10.append((n, GREEN if oof[n]["ens"] < 0.10 else ORANGE,
                    cap_off(n) if oof[n]["ens"] < 0.10 else cap_fp(n)))
    items55.append((n, ORANGE if oof[n]["ens"] >= 0.55 else GREEN,
                    cap_fp(n) if oof[n]["ens"] >= 0.55 else cap_off(n)))
render(4, 4, 1080, 852, items00, "montage16_t00327.png", 15)
render(4, 4, 1080, 852, items55, "montage16_t055.png", 15)
render(4, 4, 1240, 968, items10, "dv_t010.png", 16)

# ---------- walls / galleries ----------
render(3, 3, 932, 728, [(n, RED, cap_fire(n)) for n in wall_hi], "dv_wall_high.png", 14)
render(3, 3, 932, 728, [(n, RED, cap_fire(n)) for n in wall_lo], "dv_wall_low.png", 14)
fnt13 = font(13)
render(2, 2, 624, 488,
       [(n, RED, f"{fmt(n)} → 有火 {oof[n]['votes']}/3 · 分歧 {oof[n]['spread']:.2f}") for n in dis],
       "dv_seed_split.png", 13)
render(4, 2, 1240, 488, [(n, ORANGE, cap_fp(n)) for n in fp_hi], "dv_fp_high.png", 13)
render(4, 2, 1240, 488,
       [(n, AMBER if oof[n]["ens"] >= 0.10 else GREY, cap_fp(n)) for n in fp_lo], "dv_fp_midlow.png", 13)
render(4, 3, 1080, 641,
       [(n, ORANGE if oof[n]["ens"] >= 0.55 else (AMBER if oof[n]["ens"] >= 0.10 else GREY), cap_fp(n)) for n in gal],
       "fp_gallery12.png", 12)

# ---------- manifest ----------
def span(names):
    ss = sorted(oof[n]["ens"] for n in names)
    return [round(ss[0], 3), round(ss[-1], 3)]
man = {
    "basis": "OOF pooled ensemble (authoritative CSV dcecd4ab), votes = per-seed >= 0.03267567345",
    "wall_hi": {"names": wall_hi, "span": span(wall_hi)},
    "wall_lo": {"names": wall_lo, "span": span(wall_lo)},
    "fp_hi": {"names": fp_hi, "span": span(fp_hi)},
    "fp_lo": {"names": fp_lo, "span": span(fp_lo), "mid_span": span([n for n in fp_lo if oof[n]['ens']>=0.10]), "low_span": span([n for n in fp_lo if oof[n]['ens']<0.10])},
    "dis": {"names": dis, "spread_span": [round(min(oof[n]['spread'] for n in dis),3), round(max(oof[n]['spread'] for n in dis),3)]},
    "montage16": {
        "tp_span": span(m16tp), "fp_span": span(m16fp),
        "t010": {"fp_suppressed": [n for n in m16fp if oof[n]['ens'] < 0.10]},
        "t055": {"fp_remaining": [n for n in m16fp if oof[n]['ens'] >= 0.55],
                  "tp_suppressed": [n for n in m16tp if oof[n]['ens'] < 0.55],
                  "tp_suppressed_span": span([n for n in m16tp if oof[n]['ens'] < 0.55])},
    },
    "gal": {"names": gal, "span": span(gal)},
}
json.dump(man, open(os.path.join(PB, "selection_oof_manifest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'names'})
                  for k, v in man.items()}, ensure_ascii=False, indent=1))
