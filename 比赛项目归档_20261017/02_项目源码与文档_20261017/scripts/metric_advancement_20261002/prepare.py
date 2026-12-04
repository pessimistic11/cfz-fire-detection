"""P0 数据审计与输入映射（交接版第5.1节）。

唯一图像来源 train/images（确认联接）；标签 train/train_image.json；
框 train/train_coco.json；来源为冻结CSV。逐图按 file_name 连接。
所有检查结果写 data_audit.json；任何实现错误→带日期勘误，不静默修复。
YOLO派生标签仅在新运行空间生成，官方原件不修改。
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import protocol
from .protocol import ProtocolError, dump_json, load_json_strict, sha256_file


def _load_labels_strict(path: Path) -> dict[str, int]:
    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ProtocolError(f"labels JSON 存在重复文件名键: {path}")
        return dict(pairs)

    from json import JSONDecoder

    with open(path, "r", encoding="utf-8") as f:
        d = JSONDecoder(object_pairs_hook=hook).decode(f.read())
    if not isinstance(d, dict):
        raise ProtocolError(f"labels JSON 顶层不是对象: {path}")
    labels: dict[str, int] = {}
    for k, v in d.items():
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ProtocolError(f"标签必须严格整数0/1: {k}={v!r}")
        labels[k] = v
    return labels


def _load_coco_strict(path: Path) -> dict:
    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ProtocolError(f"COCO JSON 存在重复键: {path}")
        return dict(pairs)

    from json import JSONDecoder

    with open(path, "r", encoding="utf-8") as f:
        d = JSONDecoder(object_pairs_hook=hook).decode(f.read())
    if not isinstance(d, dict):
        raise ProtocolError(f"COCO JSON 顶层不是对象: {path}")
    for key in ("images", "annotations", "categories"):
        lst = d.get(key)
        if not isinstance(lst, list):
            raise ProtocolError(f"COCO 缺少 {key}")
        if any(not isinstance(x, dict) for x in lst):
            raise ProtocolError(f"COCO {key} 含非对象元素")
    return d


def _load_source_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"file_name", "label", "source_family", "fold", "sha256", "phash64", "width", "height", "bytes"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ProtocolError(f"来源CSV缺列: {reader.fieldnames}")
        return list(reader)


def _image_iter(images_dir: Path):
    for p in sorted(images_dir.iterdir()):
        if p.is_file():
            yield p


def _derive_yolo_line(bbox, cw: int, ch: int):
    """唯一派生政策（protocol.BOX_DERIVATION_POLICY）：交叠截断→归一化txt行。

    返回 (line|None, policy_class, overshoot_px, clipped_xyxy)。
    policy_class ∈ {exact, epsilon_clip(越界∈(0,1e-9]px), intersection_clip(>1e-9px), degenerate}。
    """
    x, yb, w, h = (float(v) for v in bbox)
    x1 = max(0.0, x)
    y1 = max(0.0, yb)
    x2 = min(float(cw), x + w)
    y2 = min(float(ch), yb + h)
    overshoot = max(0.0, -x, -yb, x + w - float(cw), yb + h - float(ch))
    if x2 <= x1 or y2 <= y1:
        return None, "degenerate", overshoot, [x1, y1, x2, y2]
    cx = (x1 + x2) / 2.0 / cw
    cy = (y1 + y2) / 2.0 / ch
    nw = (x2 - x1) / cw
    nh = (y2 - y1) / ch
    if overshoot > 1e-9:
        policy_class = "intersection_clip"
    elif overshoot > 0.0:
        policy_class = "epsilon_clip"
    else:
        policy_class = "exact"
    return f"0 {cx:.9f} {cy:.9f} {nw:.9f} {nh:.9f}", policy_class, overshoot, [x1, y1, x2, y2]


def run_prepare(run_root: Path, *, dataset_root: Path | None = None, project_root: Path | None = None) -> dict:
    project_root = Path(project_root) if project_root else protocol.PROJECT_ROOT
    dataset_root = Path(dataset_root) if dataset_root else project_root

    images_dir = Path(dataset_root) / protocol.IMAGES_DIR
    labels_path = Path(dataset_root) / protocol.LABELS_JSON
    coco_path = Path(dataset_root) / protocol.COCO_JSON
    csv_path = Path(project_root) / protocol.SOURCE_CSV
    for p in (images_dir, labels_path, coco_path, csv_path):
        protocol.assert_path_allowed(p)
        if not p.exists():
            raise ProtocolError(f"输入不存在: {p}")

    input_dir = run_root / "input"
    audit: dict = {"schema_version": 1, "stage": "prepare"}

    # ---- 来源CSV哈希冻结核对 ----
    csv_sha = sha256_file(csv_path)
    audit["source_csv_sha256"] = {"actual": csv_sha, "expected": protocol.SOURCE_CSV_SHA256,
                                  "match": csv_sha == protocol.SOURCE_CSV_SHA256}
    if csv_sha != protocol.SOURCE_CSV_SHA256:
        raise ProtocolError("来源CSV SHA256 与冻结哈希不一致")

    # ---- 三清单加载与键集合 ----
    labels = _load_labels_strict(labels_path)
    coco = _load_coco_strict(coco_path)
    csv_rows = _load_source_csv(csv_path)

    if len(csv_rows) != len({r["file_name"] for r in csv_rows}):
        raise ProtocolError("来源CSV file_name 重复")
    csv_names = {r["file_name"] for r in csv_rows}

    coco_images = coco["images"]
    ids = [im["id"] for im in coco_images]
    if len(ids) != len(set(ids)):
        raise ProtocolError("COCO image_id 重复")
    coco_names = [im["file_name"] for im in coco_images]
    if len(coco_names) != len(set(coco_names)):
        raise ProtocolError("COCO file_name 重复")

    name_sets = {"labels": set(labels), "coco": set(coco_names), "csv": csv_names}
    audit["name_set_sizes"] = {k: len(v) for k, v in name_sets.items()}
    if len(labels) != 1100 or len(coco_names) != 1100 or len(csv_rows) != 1100:
        raise ProtocolError(f"三清单数量不是1100: {audit['name_set_sizes']}")
    if not (name_sets["labels"] == name_sets["coco"] == name_sets["csv"]):
        for a, b in (("labels", "coco"), ("labels", "csv"), ("coco", "csv")):
            only_a = sorted(name_sets[a] - name_sets[b])
            only_b = sorted(name_sets[b] - name_sets[a])
            if only_a or only_b:
                audit[f"mismatch_{a}_vs_{b}"] = {"only_" + a: only_a[:20], "only_" + b: only_b[:20]}
        raise ProtocolError("三清单文件名集合不一致（大小写敏感逐名比较）")

    # ---- 标签计数与COCO类别 ----
    label_counts = Counter(labels.values())
    if label_counts[1] != 864 or label_counts[0] != 236:
        raise ProtocolError(f"正负计数不是864/236: {dict(label_counts)}")
    cats = coco["categories"]
    if len(cats) != 1 or cats[0].get("id") != 0 or cats[0].get("name") != "fire":
        raise ProtocolError(f"COCO类别不是单类fire=0: {cats}")
    anns = coco["annotations"]
    if len(anns) != 1445:
        raise ProtocolError(f"框记录不是1445: {len(anns)}")
    if any(a["category_id"] != 0 for a in anns):
        raise ProtocolError("存在 category_id != 0 的框（烟雾等不得映射为正类）")

    img_by_id = {im["id"]: im for im in coco_images}
    anns_by_img = defaultdict(list)
    for a in anns:
        iid = a["image_id"]
        if iid not in img_by_id:
            raise ProtocolError(f"annotation 引用不存在的 image_id: {iid}")
        anns_by_img[iid].append(a)

    boxes_per_image = {}
    for name, y in labels.items():
        im = next(im for im in coco_images if im["file_name"] == name)
        n = len(anns_by_img.get(im["id"], []))
        boxes_per_image[name] = n
        if y == 1 and n < 1:
            raise ProtocolError(f"正图无fire框: {name}")
        if y == 0 and n != 0:
            raise ProtocolError(f"负图存在fire框: {name} ({n})")

    # EXIF 尺寸约定已在逐图循环中按上述约定核对；向审计写入约定说明
    audit["exif_convention"] = {
        "coco_frame": "EXIF纠正后画面（COCO width/height 与 bbox 坐标帧）",
        "source_csv_frame": "原始文件尺寸（未做EXIF转置）",
        "evidence": "20250526_firesmoke_00845.jpg orientation=8：raw 720x1280、corrected 1280x720；"
                    "COCO=1280x720 且框在纠正帧内；CSV=720x1280=raw。全池其余1099张 orientation=1 两帧相同。",
    }

    audit["labels"] = {"positive": label_counts[1], "negative": label_counts[0]}
    audit["coco"] = {"images": len(coco_images), "annotations": len(anns), "categories": cats}

    # ---- 逐图尺寸/EXIF/损坏 与 bbox 范围 ----
    from PIL import Image, ImageOps

    csv_by_name = {r["file_name"]: r for r in csv_rows}
    per_image = []
    sha_dupes = defaultdict(list)
    size_mismatch = []
    box_problems = []
    box_overshoots = []
    exif_mismatch = []
    damaged = []
    for p in _image_iter(images_dir):
        name = p.name
        if name not in labels:
            raise ProtocolError(f"images 目录存在清单外文件: {name}")
        row = csv_by_name[name]
        rec: dict = {"file_name": name, "fold": int(row["fold"]), "label": labels[name]}
        try:
            with Image.open(p) as im:
                im.load()
                raw_w, raw_h = im.size
                mode = im.mode
                exif = im.getexif()
                orientation = int(exif.get(274, 1) or 1)
        except Exception as e:  # noqa: BLE001 — 损坏文件必须记录
            damaged.append({"file_name": name, "error": repr(e)})
            raise ProtocolError(f"图片损坏或不可解码: {name}: {e!r}") from e
        rec["mode"] = mode
        rec["exif_orientation"] = orientation
        rec["raw_size"] = [raw_w, raw_h]
        # EXIF 纠正后画面尺寸。已查明的全池约定（见 data_audit.exif_convention）：
        # COCO width/height 与框坐标采用纠正后画面；来源CSV width/height 记录原始文件尺寸。
        cw, ch = (raw_w, raw_h) if orientation in (1, 2, 3, 4) else (raw_h, raw_w)
        rec["corrected_size"] = [cw, ch]
        coco_im = next(im for im in coco_images if im["file_name"] == name)
        cw_json, ch_json = coco_im["width"], coco_im["height"]
        if [int(cw_json), int(ch_json)] != [int(cw), int(ch)]:
            exif_mismatch.append({
                "file_name": name, "orientation": orientation,
                "raw": [raw_w, raw_h], "corrected": [cw, ch], "coco": [cw_json, ch_json],
            })
        csv_w, csv_h = int(row["width"]), int(row["height"])
        if [csv_w, csv_h] != [int(raw_w), int(raw_h)]:
            size_mismatch.append({"file_name": name, "csv": [csv_w, csv_h], "raw": [raw_w, raw_h]})
        # bbox 范围（EXIF纠正帧坐标）。小越界（≤1%短边）显式记录并在派生时截断；
        # 大越界停止需人工审定，不静默处理。
        for a in anns_by_img.get(coco_im["id"], []):
            x, y, w, h = a["bbox"]
            if not all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf") for v in (x, y, w, h)):
                box_problems.append({"file_name": name, "bbox": a["bbox"], "reason": "非有限"})
                continue
            if w <= 0 or h <= 0:
                box_problems.append({"file_name": name, "bbox": a["bbox"], "reason": "w/h<=0"})
                continue
            overshoot = max(0.0, -x, -y, x + w - cw, y + h - ch)
            if overshoot > 0.01 * min(cw, ch):
                box_problems.append({
                    "file_name": name, "ann_id": a["id"], "bbox": a["bbox"], "size": [cw, ch],
                    "overshoot_px": overshoot, "reason": "越界超过短边1%，需人工审定",
                })
            elif overshoot > 1e-9:
                box_overshoots.append({
                    "file_name": name, "ann_id": a["id"], "bbox": a["bbox"], "size": [cw, ch],
                    "overshoot_px": overshoot,
                })
        # SHA 与字节数
        sha = sha256_file(p)
        size_bytes = p.stat().st_size
        rec["sha256"] = sha
        rec["bytes"] = size_bytes
        if sha != row["sha256"]:
            raise ProtocolError(f"SHA256 与来源CSV不一致: {name}")
        if size_bytes != int(row["bytes"]):
            raise ProtocolError(f"字节数与来源CSV不一致: {name}")
        sha_dupes[sha].append(name)
        per_image.append(rec)

    if len(per_image) != 1100:
        raise ProtocolError(f"实际图片数不是1100: {len(per_image)}")
    if exif_mismatch:
        audit["exif_frame_mismatch"] = exif_mismatch
        raise ProtocolError(f"EXIF纠正画面与COCO尺寸不匹配 {len(exif_mismatch)} 张；停止并查明，不静默变换标签")
    if size_mismatch:
        raise ProtocolError(f"来源CSV尺寸与EXIF纠正画面不匹配: {size_mismatch[:5]}")
    if box_problems:
        audit["box_problems"] = box_problems
        raise ProtocolError(f"bbox 存在 {len(box_problems)} 处严重问题；不静默clip，停止")
    audit["box_overshoot_disclosure"] = {
        "policy": "越界≤1%短边的框在审计中逐条披露；YOLO派生标签对该框显式截断到[0,1]，官方COCO原件不修改",
        "n_boxes": len(box_overshoots),
        "boxes": box_overshoots,
    }

    # ---- 跨来源精确重复检查 ----
    cross_source_dupes = []
    for sha, names in sha_dupes.items():
        if len(names) > 1:
            fams = {csv_by_name[n]["source_family"] for n in names}
            if len(fams) > 1:
                cross_source_dupes.append({"sha256": sha, "files": names, "families": sorted(fams)})
    audit["cross_source_exact_duplicates"] = cross_source_dupes
    same_source_dupes = [
        {"sha256": sha, "files": names} for sha, names in sha_dupes.items() if len(names) > 1
    ]
    audit["same_source_sha_duplicates"] = [
        d for d in same_source_dupes if len({csv_by_name[n]["source_family"] for n in d["files"]}) == 1
    ]
    if cross_source_dupes:
        # 已知精确重复不得宣称隔离通过：停止并等待来源审定/排除修订
        audit["status"] = "STOPPED_CROSS_SOURCE_DUPLICATE"
        dump_json(audit, run_root / "input" / "data_audit.json")
        raise ProtocolError(
            f"发现跨来源精确重复 {len(cross_source_dupes)} 组；停止正式隔离评估，先审定来源/排除修订"
        )

    # ---- 来源角色核对 ----
    fold_counts = defaultdict(lambda: {"pos": 0, "neg": 0, "total": 0})
    fold_family = {}
    for r in csv_rows:
        f = int(r["fold"])
        fold_counts[f]["pos" if labels[r["file_name"]] == 1 else "neg"] += 1
        fold_counts[f]["total"] += 1
        fold_family[f] = r["source_family"]
    fold_table = []
    for f in sorted(fold_counts):
        fold_table.append({"fold": f, "source_family": fold_family[f], **fold_counts[f]})
    expected = {e["fold"]: e for e in protocol.EXPECTED_FOLD_TABLE}
    for e in fold_table:
        x = expected[e["fold"]]
        if (e["source_family"], e["pos"], e["neg"], e["total"]) != (x["source_family"], x["pos"], x["neg"], x["total"]):
            raise ProtocolError(f"fold 计数与冻结表不符: {e} vs {x}")
    audit["fold_table"] = fold_table

    # ---- YOLO 派生标签（仅运行空间；政策=protocol.BOX_DERIVATION_POLICY 交叠截断） ----
    labels_dir = input_dir / "yolo_labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    roundtrip_errors = []
    degenerate_boxes = []
    box_manifest = []
    n_real_overshoot = 0
    n_epsilon_clip = 0
    labels_sha: dict[str, str] = {}
    n_empty_label_files = 0
    for name, y in labels.items():
        coco_im = next(im for im in coco_images if im["file_name"] == name)
        cw, ch = next(r["corrected_size"] for r in per_image if r["file_name"] == name)
        txt_path = labels_dir / (Path(name).stem + ".txt")
        lines = []
        for a in anns_by_img.get(coco_im["id"], []):
            x, yb, w, h = a["bbox"]
            line, policy_class, overshoot, clipped = _derive_yolo_line(a["bbox"], cw, ch)
            if policy_class == "degenerate":
                degenerate_boxes.append({"file_name": name, "ann_id": a["id"], "bbox": a["bbox"]})
                continue
            if policy_class == "intersection_clip":
                n_real_overshoot += 1
            elif policy_class == "epsilon_clip":
                n_epsilon_clip += 1
            box_manifest.append({
                "file_name": name, "ann_id": a["id"], "policy_class": policy_class,
                "overshoot_px": overshoot,
                "official_bbox": [x, yb, w, h],
                "clipped_xyxy": clipped,
            })
            lines.append(line)
            # 可逆重建：文本→xywh，与交叠框比较（相对误差≤1e-6）
            x1, y1, x2, y2 = clipped
            rcx, rcy, rnw, rnh = (float(v) for v in line.split()[1:])
            rx = (rcx - rnw / 2.0) * cw
            ry = (rcy - rnh / 2.0) * ch
            rw = rnw * cw
            rh = rnh * ch
            denom_w = max(abs(x2 - x1), 1e-9)
            denom_h = max(abs(y2 - y1), 1e-9)
            if abs(rx - x1) / denom_w > 1e-6 or abs(ry - y1) / denom_h > 1e-6 or \
               abs(rw - (x2 - x1)) / denom_w > 1e-6 or abs(rh - (y2 - y1)) / denom_h > 1e-6:
                roundtrip_errors.append({"file_name": name, "ann_id": a["id"]})
        if not lines:
            n_empty_label_files += 1
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        labels_sha[txt_path.name] = sha256_file(txt_path)
    if degenerate_boxes:
        audit["degenerate_boxes"] = degenerate_boxes
        raise ProtocolError(f"交叠后退化框 {len(degenerate_boxes)} 处；停止披露后处理")
    if roundtrip_errors:
        audit["roundtrip_errors"] = roundtrip_errors
        raise ProtocolError(f"YOLO派生标签可逆重建超差 {len(roundtrip_errors)} 处")
    if len(box_manifest) != len(anns):
        raise ProtocolError(f"派生框条数 {len(box_manifest)} != 官方 {len(anns)}")
    if n_real_overshoot != len(box_overshoots):
        raise ProtocolError(f"真实越界分类计数 {n_real_overshoot} != 扫描 {len(box_overshoots)}")
    if n_empty_label_files != 236:
        raise ProtocolError(f"空标签文件数 {n_empty_label_files} != 236")
    audit["box_overshoot_disclosure"] = {
        "policy_ref": "protocol.BOX_DERIVATION_POLICY；日期勘误见 reports/metric_advancement/派生标签越界框政策勘误_20261002.md",
        "n_boxes": len(box_overshoots),
        "boxes": box_overshoots,
        "epsilon_clip_count": n_epsilon_clip,
        "degenerate_count": 0,
    }
    dump_json({
        "policy": protocol.BOX_DERIVATION_POLICY,
        "n_boxes": len(box_manifest),
        "n_empty_label_files": n_empty_label_files,
        "n_real_overshoot": n_real_overshoot,
        "n_epsilon_clip": n_epsilon_clip,
        "boxes": box_manifest,
        "real_overshoot": [b for b in box_manifest if b["policy_class"] == "intersection_clip"],
        "epsilon_clip": [b for b in box_manifest if b["policy_class"] == "epsilon_clip"],
    }, input_dir / "derived_labels_manifest.json")
    dump_json(labels_sha, input_dir / "labels_sha256.json")
    dump_json({r["file_name"]: r["sha256"] for r in per_image}, input_dir / "members_sha256.json")

    # ---- 输入映射与角色清单 ----
    shutil.copyfile(csv_path, input_dir / "source_split.csv")
    mapping = {
        "file_name": [r["file_name"] for r in per_image],
        "by_fold": {str(f): sorted(r["file_name"] for r in per_image if r["fold"] == f) for f in range(5)},
    }
    dump_json(mapping, input_dir / "input_mapping.json")
    dump_json({
        "images_dir_resolved": str(images_dir),
        "labels_json_resolved": str(labels_path),
        "coco_json_resolved": str(coco_path),
        "source_csv_resolved": str(csv_path),
    }, input_dir / "resolved_paths.json")

    # ---- 核心哈希 ----
    core = {
        "labels_json": sha256_file(labels_path),
        "coco_json": sha256_file(coco_path),
        "source_csv": csv_sha,
        "n3_authoritative_oof": protocol.N3_ANCHOR["authoritative_oof_sha256"],
        "n3_baseline_json": sha256_file(project_root / protocol.N3_ANCHOR["baseline_json"]),
        "n3_weights": {
            w["seed"]: sha256_file(project_root / w["repo_path"])
            for w in _load_n3_weights(project_root)
        },
    }
    dump_json(core, run_root / "input" / "core_hashes.json")

    audit["derived_labels_dir"] = str(labels_dir)
    audit["status"] = "OK"
    audit["per_image_head"] = per_image[:5]
    audit["n_images_audited"] = len(per_image)
    dump_json(audit, run_root / "input" / "data_audit.json")

    # 成员级 Dij/Eo 训练数核对
    from . import splits as _splits

    source_counts = {int(e["fold"]): e["total"] for e in fold_table}
    mism = _splits.member_member_counts(source_counts)
    if mism:
        raise ProtocolError(f"Dij/Eo 成员级训练数与锚点不符: {mism}")
    tg = _splits.verify_task_graph()
    if not tg["ok"]:
        raise ProtocolError(f"任务图自检失败: {tg['problems']}")
    dump_json(tg, run_root / "input" / "task_graph_check.json")

    return audit


def verify_prepared(run_root: Path) -> dict:
    """verify 阶段：只读复核 prepare 产物（核心哈希、审计状态、派生标签可逆性抽查）。"""
    input_dir = run_root / "input"
    audit = load_json_strict(input_dir / "data_audit.json")
    if audit.get("status") != "OK":
        raise ProtocolError("data_audit.json 状态不是 OK")
    core = load_json_strict(input_dir / "core_hashes.json")

    project_root = protocol.PROJECT_ROOT
    checks = {
        "labels_json": sha256_file(project_root / protocol.LABELS_JSON) == core["labels_json"],
        "coco_json": sha256_file(project_root / protocol.COCO_JSON) == core["coco_json"],
        "source_csv": sha256_file(project_root / protocol.SOURCE_CSV) == core["source_csv"],
    }
    if not all(checks.values()):
        raise ProtocolError(f"核心输入哈希漂移: {checks}")

    # 全量派生标签复核（1100文件逐字节；全部1445框+236空标签；不复用prepare的派生代码）
    mapping = protocol.load_json(input_dir / "input_mapping.json")
    coco = _load_coco_strict(project_root / protocol.COCO_JSON)
    img_by_name = {im["file_name"]: im for im in coco["images"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    resolved = protocol.load_json(input_dir / "resolved_paths.json")
    images_dir = Path(resolved["images_dir_resolved"])
    from PIL import Image

    manifest = load_json_strict(input_dir / "derived_labels_manifest.json")
    labels_sha = load_json_strict(input_dir / "labels_sha256.json")
    n_boxes_checked = 0
    n_empty_checked = 0
    for name in mapping["file_name"]:
        with Image.open(images_dir / name) as im:
            im.load()
            cw, ch = im.size  # EXIF纠正后（EXIF>4时交换）
            exif = im.getexif()
            orientation = int(exif.get(274, 1) or 1)
            if orientation >= 5:
                cw, ch = ch, cw
        coco_im = img_by_name[name]
        lines = []
        for a in anns_by_img.get(coco_im["id"], []):
            x, yb, w, h = a["bbox"]
            # 独立实现交叠截断（政策见 protocol.BOX_DERIVATION_POLICY）
            x1 = max(0.0, x)
            y1 = max(0.0, yb)
            x2 = min(float(cw), x + w)
            y2 = min(float(ch), yb + h)
            if x2 <= x1 or y2 <= y1:
                raise ProtocolError(f"复核出现退化框: {name}/{a['id']}")
            lines.append(f"0 {(x1 + x2) / 2.0 / cw:.9f} {(y1 + y2) / 2.0 / ch:.9f} "
                         f"{(x2 - x1) / cw:.9f} {(y2 - y1) / ch:.9f}")
            n_boxes_checked += 1
        if not lines:
            n_empty_checked += 1
        expected_text = "\n".join(lines) + ("\n" if lines else "")
        txt = run_root / "input" / "yolo_labels" / (Path(name).stem + ".txt")
        actual = txt.read_text(encoding="utf-8")
        if actual != expected_text:
            raise ProtocolError(f"派生标签复核不一致: {name}")
        if sha256_file(txt) != labels_sha[txt.name]:
            raise ProtocolError(f"派生标签SHA与labels_sha256.json不一致: {name}")
    if n_boxes_checked != 1445 or n_empty_checked != 236:
        raise ProtocolError(f"全量复核计数不符: boxes={n_boxes_checked} empty={n_empty_checked}")
    if len(manifest["boxes"]) != 1445 or manifest["n_real_overshoot"] != len(manifest["real_overshoot"]):
        raise ProtocolError("derived_labels_manifest 计数不符")
    # 披露框逐条核验（ann_id、官方bbox、交叠截断后xyxy）
    ann_by_id = {a["id"]: a for a in coco["annotations"]}
    coco_img_by_id = {im["id"]: im for im in coco["images"]}
    for b in manifest["real_overshoot"]:
        a = ann_by_id.get(b["ann_id"])
        if a is None or a["bbox"] != b["official_bbox"]:
            raise ProtocolError(f"披露框 ann_id 与官方不一致: {b}")
        x, yb, w, h = b["official_bbox"]
        cim = coco_img_by_id[a["image_id"]]
        cw, ch = cim["width"], cim["height"]
        exp = [max(0.0, x), max(0.0, yb), min(float(cw), x + w), min(float(ch), yb + h)]
        if b["clipped_xyxy"] != exp:
            raise ProtocolError(f"披露框截断值与复核不一致: {b}")
        if b["policy_class"] != "intersection_clip" or b["overshoot_px"] <= 1e-9:
            raise ProtocolError(f"披露框分类不符: {b}")
    if len(manifest["real_overshoot"]) != 4:
        raise ProtocolError(f"真实越界框数不是4: {len(manifest['real_overshoot'])}")
    for b in manifest["epsilon_clip"]:
        if not (0.0 < b["overshoot_px"] <= 1e-9):
            raise ProtocolError(f"epsilon类越界量不符: {b}")
    n_exact = sum(1 for b in manifest["boxes"] if b["policy_class"] == "exact")
    if n_exact + len(manifest["epsilon_clip"]) + len(manifest["real_overshoot"]) != 1445:
        raise ProtocolError("框分类计数不符")

    result = {"recheck": checks, "derived_label_full_recheck": len(mapping["file_name"]),
              "boxes_checked": n_boxes_checked, "empty_label_files_checked": n_empty_checked,
              "real_overshoot_boxes": len(manifest["real_overshoot"]),
              "epsilon_clip_boxes": manifest["n_epsilon_clip"], "ok": True}
    dump_json(result, run_root / "input" / "verify_recheck.json")
    return result


def _load_n3_weights(project_root: Path) -> list[dict]:
    cfg = protocol.load_json(project_root / protocol.N3_ANCHOR["baseline_json"])
    return cfg["weights"]
