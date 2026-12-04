# -*- coding: utf-8 -*-
# 阶段1：从全量权威 OOF CSV 按分数段确定性选样（不限于已有实跑池），
#        把新选中的原图复制到 stage_in_oof/ 供冻结管线推理。
import csv, json, os, shutil

PB = os.path.dirname(os.path.abspath(__file__))
OOF_CSV = "F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv"
IMG_ROOTS = [
    "F:/AI/fire_project/datasets/fire_yolo/images/train",
    "F:/AI/fire_project/datasets/fire_yolo/images/val",
    "F:/AI/fire_project/datasets/fire_yolo_dfire_balanced_v1/images/train",
    "F:/AI/fire_project/datasets/fire_yolo_dfire_hardneg_v1/images/train",
]
SEEDS = ("seed20260721", "seed20260722", "seed20260723")

oof = {}
for r in csv.DictReader(open(OOF_CSV, encoding="utf-8")):
    ss = [float(r[k]) for k in SEEDS]
    oof[r["file_name"]] = {"label": int(r["true_label"]), "ens": float(r["ensemble_score"]),
                           "spread": max(ss) - min(ss)}

sel = json.load(open(os.path.join(PB, "sample_selection.json"), encoding="utf-8"))
M16 = set(sel["sel_tp"] + sel["sel_fp"])
GAL = set(sel["gal"])

def bucket_select(pool, buckets, k, exclude):
    # bucket item: (lo, hi, n_take, asc)；asc=True 取桶内最低分（用于真低分展示）
    taken = []
    for lo, hi, n, *rest in buckets:
        asc = rest[0] if rest else False
        cand = sorted([x for x in pool if x[0] not in exclude and lo <= x[1] < hi],
                      key=lambda x: ((x[1], x[0]) if asc else (-x[1], x[0])))
        for x in cand[:n]:
            taken.append(x[0]); exclude.add(x[0])
    if len(taken) < k:
        rest2 = sorted([x for x in pool if x[0] not in exclude], key=lambda x: (-x[1], x[0]))
        for x in rest2[: k - len(taken)]:
            taken.append(x[0]); exclude.add(x[0])
    return taken[:k]

pos = [(n, d["ens"]) for n, d in oof.items() if d["label"] == 1]
neg = [(n, d["ens"]) for n, d in oof.items() if d["label"] == 0]

wall_hi = bucket_select(pos, [(0.72, 0.78, 2, True), (0.78, 0.83, 2, False), (0.83, 0.87, 2, False), (0.87, 1.0, 3, False)], 9, set(M16))
wall_lo = bucket_select(pos, [(0.08, 0.12, 3, True), (0.12, 0.18, 2, False), (0.18, 0.28, 2, False), (0.28, 0.45, 2, False)], 9, M16 | set(wall_hi))
fp_hi = bucket_select(neg, [(0.30, 0.38, 2, True), (0.38, 0.45, 2, False), (0.45, 0.55, 2, False), (0.55, 2.0, 2, False)], 8, set(M16))
fp_lo = bucket_select(neg, [(0.0327, 0.10, 4, True), (0.10, 0.15, 2, False), (0.15, 0.30, 2, False)], 8, M16 | set(fp_hi))
sp_pool = sorted(((n, d["spread"]) for n, d in oof.items()
                  if d["label"] == 1 and 0.20 <= d["spread"] <= 0.40), key=lambda x: (-x[1], x[0]))
dis = []
for n, s in sp_pool:
    if n in M16 or n in wall_hi:
        continue
    dis.append(n)
    if len(dis) == 4:
        break

def span(names):
    ss = sorted(oof[n]["ens"] for n in names)
    return [round(ss[0], 3), round(ss[-1], 3)]

sets = {"wall_hi": wall_hi, "wall_lo": wall_lo, "fp_hi": fp_hi, "fp_lo": fp_lo, "dis": dis}
man = {k: {"names": v, "span": span(v)} for k, v in sets.items()}
man["dis"]["spread_span"] = [round(min(oof[n]["spread"] for n in dis), 3), round(max(oof[n]["spread"] for n in dis), 3)]
man["fp_lo"]["low_span"] = span([n for n in fp_lo if oof[n]["ens"] < 0.10])
man["fp_lo"]["mid_span"] = span([n for n in fp_lo if oof[n]["ens"] >= 0.10])
man["gal"] = {"names": sorted(GAL), "span": span(GAL)}
man["montage16"] = {"names": sorted(M16), "tp_span": span(sel["sel_tp"]), "fp_span": span(sel["sel_fp"])}

# 需要新推理的图（无实跑框数据的）
need = sorted(set(sets["wall_hi"] + sets["wall_lo"] + sets["fp_hi"] + sets["fp_lo"] + sets["dis"]))
outdir = os.path.join(PB, "stage_in_oof")
os.makedirs(outdir, exist_ok=True)
copied = 0
for n in need:
    base = os.path.splitext(n)[0]
    src = None
    for root in IMG_ROOTS:
        p = os.path.join(root, n)
        if os.path.exists(p):
            src = p; break
        for f in os.listdir(root):
            if f.startswith(base + "."):
                src = os.path.join(root, f); break
        if src:
            break
    assert src, f"image not found: {n}"
    dst = os.path.join(outdir, n)
    if not os.path.exists(dst):
        shutil.copy2(src, dst)
    copied += 1
man["need_inference"] = need
json.dump(man, open(os.path.join(PB, "oof_sets.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("selected sets:", {k: (v["span"] if "span" in v else None) for k, v in man.items() if k != "need_inference"})
print("dis spread:", man["dis"]["spread_span"], "| fp_lo low:", man["fp_lo"]["low_span"], "mid:", man["fp_lo"]["mid_span"])
print("images to infer:", len(need), "copied:", copied)
