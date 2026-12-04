"""C 路跨场景验证入口。复用已冻结的光源复判与 N3 推理、配对代码。"""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter
import traceback

BASE = Path(__file__).resolve().parents[2]
LEGACY = BASE / "三路免训练实验_20261124/C_N3保护"
LIGHT_ROOT = BASE / "光源定位复判实施_20261124"
LIGHT_REF = LIGHT_ROOT / "D/只查光源实测_20261124_尝试2"
A_REF = LIGHT_ROOT / "A/R1_b_handoff_01"
MODEL = LIGHT_ROOT / "B/00_模型缓存/GroundingDINO_tiny_a2bb814"
B_BINDING = LIGHT_ROOT / "B/日志/模型与环境清单_20261124.json"
N3_LOCK = LEGACY / "out/C_N3规则冻结_20261124.json"
N3_LOCK_SHA = "21bf71e45c304b110356b92301f44200cf75b99c01246dd46828197dd0c46ccd"
DINO_SCRIPT = LIGHT_ROOT / "B/01_脚本/b_detector_20261124.py"
PIXEL_SCRIPT = LIGHT_ROOT / "A/light_recheck.py"
OLD_PROTOCOL = LIGHT_ROOT / "A/protocol_20261124.json"
PROMPT = "lamp. light bulb. vehicle headlight. window. doorway."
ANCHORS = {
    "C0017": ("independent_49", "A_C49_recheck.jsonl", LIGHT_ROOT / "C/independent_01"),
    "D724": ("historical_D", "A_D284_recheck.jsonl", BASE.parent / "离线火情规则研究_1200张_20261123"),
}
SEEDS = (20260721, 20260722, 20260723)
META = ("capture_component", "source", "camera_id", "event_id", "imaging_type")
HEX = re.compile(r"[0-9a-f]{64}")


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_rows(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in data:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def signature(path):
    return {"path": str(path.resolve()), "sha256": sha(path)}


def pinned(path, expected):
    result = signature(path)
    if result["sha256"] != expected:
        raise ValueError(f"SHA-256 不符 {path}: {result['sha256']} != {expected}")
    return result


def verified(record):
    path = Path(record["path"])
    pinned(path, record["sha256"])
    return path


def read_n3_lock():
    pinned(N3_LOCK, N3_LOCK_SHA)
    return read_json(N3_LOCK)


def lock_outputs(folder):
    return {str(path.relative_to(folder)): signature(path)
            for path in sorted(folder.rglob("*")) if path.is_file() and path.name != "receipt.json"}


def verify_outputs(receipt):
    for record in receipt["outputs"].values():
        verified(record)


def identity(row):
    return {name: row[name] for name in ("image_id", "image_sha256")}


def indexed(data, name, *, image_unique=False):
    found = {}
    hashes = set()
    for row in data:
        key = row["image_id"]
        digest = row["image_sha256"]
        if not isinstance(key, str) or not key.strip() or not isinstance(digest, str) or not HEX.fullmatch(digest):
            raise ValueError(f"{name} 身份格式错误: {key!r}, {digest!r}")
        if key in found or (image_unique and digest in hashes):
            raise ValueError(f"{name} 重复 ID 或原图 SHA: {key}")
        found[key] = row
        hashes.add(digest)
    return found


def joined(left, right, name):
    if left.keys() != right.keys():
        raise ValueError(f"{name} 漏项/多项: {sorted(left.keys() - right.keys())} / {sorted(right.keys() - left.keys())}")
    for key, row in left.items():
        if right[key]["image_sha256"] != row["image_sha256"]:
            raise ValueError(f"{name} 原图 SHA 错配: {key}")


def checked_rows(path, manifest, name):
    found = indexed(rows(path), name)
    joined(manifest, found, name)
    return found


def flag(value, field):
    if type(value) not in (int, bool) or value not in (0, 1):
        raise ValueError(f"{field} 须为 0/1: {value!r}")
    return int(value)


def manifest_rows(path, anchor=False):
    members = indexed(rows(path), "盲清单", image_unique=True)
    if not members:
        raise ValueError("盲清单为空")
    for key, row in members.items():
        if {"fire_label", "small_fire_label", "fire_with_light", "light_attribution", "truth"} & row.keys():
            raise ValueError(f"盲清单含标签: {key}")
        if not isinstance(row.get("path"), str) or not row["path"].strip():
            raise ValueError(f"缺少图片路径: {key}")
        if anchor:
            continue
        for name in ("capture_component", "source", "camera_id", "imaging_type"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"{key}: {name} 缺失")
        if "event_id" not in row or (row["event_id"] is not None and
                                    (not isinstance(row["event_id"], str) or not row["event_id"].strip())):
            raise ValueError(f"{key}: event_id 须为字符串或 null")
    return members


def pass_receipt(folder, stage, **data):
    bundle = {"status": "ok", "stage": stage, "adapter": signature(Path(__file__)),
              **data, "outputs": lock_outputs(folder)}
    target = folder / "receipt.json"
    write_json(target, bundle)
    print(f"{stage}: {target}", flush=True)


def anchor_input(args, out):
    lock = read_n3_lock()
    manifests, views = [], []
    inputs = {"freeze": signature(N3_LOCK)}
    keys = args.ids or list(ANCHORS)
    for key in keys:
        group, cache_name, image_root = ANCHORS[key]
        cache = A_REF / cache_name
        inputs[group] = pinned(cache, lock["hashes"][
            "a_cache_independent" if group == "independent_49" else "a_cache_historical"])
        selected = [row for row in rows(cache) if row["image_id"] == key]
        if len(selected) != 1:
            raise ValueError(f"历史锚点数量不符: {key}")
        row = selected[0]
        image = (image_root / row["path"]).resolve()
        pinned(image, row["image_sha256"])
        manifests.append({**identity(row), "path": str(image), "capture_component": group,
                          "source": group, "camera_id": None, "event_id": None,
                          "imaging_type": "historical_anchor"})
        views.append({**identity(row), **{name: row[name] for name in
                      ("width", "height", "boxes", "logits", "p", "highest_view_index")}})
    indexed(manifests, "历史锚点", image_unique=True)
    write_rows(out / "manifest_blind_20261124.jsonl", manifests)
    write_rows(out / "visual.jsonl", views)
    pass_receipt(out, "anchor_input", inputs=inputs, members=len(manifests))


def light(args, out):
    lock = read_n3_lock()
    anchor = args.anchor_input is not None
    if anchor:
        anchor_receipt = read_json(args.anchor_input / "receipt.json")
        if anchor_receipt.get("stage") != "anchor_input" or anchor_receipt.get("status") != "ok":
            raise ValueError("历史锚点入口回执错误")
        verify_outputs(anchor_receipt)
        args.manifest = args.anchor_input / "manifest_blind_20261124.jsonl"
        args.visual = args.anchor_input / "visual.jsonl"
    elif any(value is None for value in (args.manifest, args.manifest_sha256, args.members,
                                         args.visual, args.visual_sha256)):
        raise ValueError("新组须提供盲清单、成员数、视觉缓存与两份 SHA")
    inputs = {
        "manifest": signature(args.manifest) if anchor else pinned(args.manifest, args.manifest_sha256),
        "visual": signature(args.visual) if anchor else pinned(args.visual, args.visual_sha256),
        "frozen_n3_reference": signature(N3_LOCK),
        "light_reference": pinned(LIGHT_REF / "只查光源结果_20261124.json", lock["hashes"]["light_result"]),
        "detector_code": pinned(DINO_SCRIPT, "7fec8d5e39e20004407762b2d1ac35e338b32275d22596260119855ae273b7b4"),
        "pixel_code": pinned(PIXEL_SCRIPT, "250044ad2f54ab8b899fafc9e217dc431c97e7fe4a3b640606298cac2c4bef91"),
        "light_protocol": pinned(OLD_PROTOCOL, "1a3648f92e60cb57f8ae2d862400c635c1b46703419ca7f1f95cf4ac44600fde"),
        "detector_model_reference": pinned(B_BINDING, "7cabac08782ddb40708190d9461f727c8ad2ed2a1a10e3f4ca80279c8aaff4f5"),
    }
    manifest = manifest_rows(args.manifest, anchor)
    if len(manifest) != (anchor_receipt["members"] if anchor else args.members):
        raise ValueError("盲清单成员数与冻结数不符")
    cache = []
    for row in rows(args.visual):
        if "image_id" not in row and "sha256" in row:
            row = {**row, "image_id": row["id"], "image_sha256": row["sha256"]}
        cache.append(row)
    cache = indexed(cache, "公共视觉")
    joined(manifest, cache, "公共视觉")
    sys.path[:0] = [str(DINO_SCRIPT.parent), str(PIXEL_SCRIPT.parent)]
    import b_detector_20261124 as detector
    cv2 = detector.ensure_opencv()
    import light_recheck as rules
    import numpy as np
    from PIL import Image
    import PIL
    import torch
    import transformers
    import safetensors

    environment = {"python": sys.version.split()[0], "torch": torch.__version__,
                   "cuda": torch.version.cuda, "transformers": transformers.__version__,
                   "cv2": cv2.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
                   "safetensors": safetensors.__version__}
    expected_env = ("3.11.0", "2.11.0+cu128", "12.8", "4.57.6", "4.13.0", "2.4.4", "12.2.0", "0.8.0")
    if tuple(environment.values()) != expected_env or not torch.cuda.is_available():
        raise ValueError(f"光源环境与冻结值不符: {environment}")
    binding = detector.binding(MODEL)
    if binding["files"] != read_json(B_BINDING)["files"]:
        raise ValueError("Grounding DINO 模型或辅助文件哈希不符")
    environment["device"] = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()
    model = None
    image_root = args.image_root or args.manifest.parent
    total_images = total_views = 0
    detector_seconds = 0.0
    root = Path(image_root).resolve()
    light_file = out / "light.jsonl"
    detections_file = out / "light_boxes.jsonl"
    with light_file.open("x", encoding="utf-8", newline="\n") as light_log, \
            detections_file.open("x", encoding="utf-8", newline="\n") as detector_log:
        for key, record in manifest.items():
            ident = identity(record)
            path = (root / record["path"]).resolve()
            stage = "validate_image"
            try:
                if not anchor and not path.is_relative_to(root):
                    raise ValueError(f"图片路径越过 --image-root: {path}")
                pinned(path, record["image_sha256"])
                pixels = rules.decode_rgb(path.read_bytes())
                reference = cache[key]
                evidence = rules.analyze_image(pixels, reference["boxes"], reference["logits"], hsv_control=True)
                for field in ("width", "height"):
                    if any(field in row and row[field] != evidence[field] for row in (reference, record)):
                        raise ValueError(f"{field} 与 EXIF 校正尺寸不符")
                for field in ("baseline_visual", "prediction_at_t0"):
                    if field in reference and flag(reference[field], field) != evidence["baseline_visual"]:
                        raise ValueError(f"{field} 与 21 视图分数不符")
                for field in ("score", "p"):
                    if field in reference and not math.isclose(reference[field], evidence["p"], abs_tol=1e-12):
                        raise ValueError(f"{field} 与 21 视图分数不符")
                for field in ("highest_view_index", "argmax_index"):
                    if field in reference and reference[field] != evidence["highest_view_index"]:
                        raise ValueError(f"{field} 与稳定 argmax 不符")
                stage = "light_detector"
                boxes = []
                if evidence["baseline_visual"]:
                    if model is None:
                        model = detector.Detector(MODEL)
                        model.prompt = PROMPT
                    plan = [("whole", evidence["whole_crop"])]
                    if evidence["context_crop"] is not None:
                        plan.append(("context", evidence["context_crop"]))
                    began = perf_counter()
                    boxes = detector.run_image(model, Image.fromarray(pixels), plan)
                    detector_seconds += perf_counter() - began
                    total_images += 1
                    total_views += len(boxes)
                    for box in boxes:
                        detector_log.write(json.dumps({**ident, **box}, ensure_ascii=False, allow_nan=False) + "\n")
                    detector_log.flush()
                    if any(detector.normalize_label(item["text_label"]) == "flame"
                           for box in boxes for item in box["detections"]):
                        raise ValueError("只查光源结果出现 flame")
                verdict = rules.decide(evidence, boxes)
                gray = float(np.mean(pixels.max(axis=2) - pixels.min(axis=2) <= 8))
                result = {**ident, **{field: record.get(field) for field in META},
                          "absolute_path": str(path), "p_original": evidence["p"],
                          **{field: evidence[field] for field in
                             ("width", "height", "highest_view_index", "highest_view_box")},
                          "gray_fraction": gray, "pure_055": evidence["baseline_visual"],
                          "highest": evidence["baseline_visual_hsv"], "light": verdict["prediction"],
                          "light_status": verdict["detector_status"], "light_reasons": verdict["reasons"],
                          "bright_components": [{name: component[name] for name in ("box", "centroid")}
                                                for component in (evidence["bright"] or {}).get("components", [])],
                          "light_detections": verdict["detections"]}
            except Exception as error:
                light_log.write(json.dumps({**ident, "light_status": "error", "stage": stage, "error": str(error)},
                                           ensure_ascii=False) + "\n")
                raise ValueError(f"{key} {stage}: {error}") from error
            light_log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            light_log.flush()
    for record in inputs.values():
        verified(record)
    pass_receipt(out, "light", anchor=anchor, inputs=inputs, members=len(manifest), prompt=PROMPT,
                 model=binding, environment=environment, detector_images=total_images,
                 detector_views=total_views, detector_seconds=round(detector_seconds, 3),
                 peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                 protectable=sum(protectable(row) for row in rows(light_file)), labels_read=False)


def bound_stage(folder, stage):
    receipt_path = folder / "receipt.json"
    receipt = read_json(receipt_path)
    if receipt.get("status") != "ok" or receipt.get("stage") != stage:
        raise ValueError(f"回执状态或阶段不符: {receipt_path}")
    pinned(Path(__file__), receipt["adapter"]["sha256"])
    verify_outputs(receipt)
    return receipt


def protectable(row):
    return row["pure_055"] == 1 and row["light"] == 0


def load_light(folder):
    receipt = bound_stage(folder, "light")
    manifest = manifest_rows(verified(receipt["inputs"]["manifest"]), receipt["anchor"])
    verified(receipt["inputs"]["visual"])
    light_rows = checked_rows(folder / "light.jsonl", manifest, "光源逐图")
    if len(light_rows) != receipt["members"]:
        raise ValueError("光源回执成员数不一致")
    return receipt, light_rows


def load_labels(path, digest, data):
    source = pinned(path, digest)
    labels = checked_rows(path, data, "人工标签")
    for key, row in labels.items():
        value = row["fire_label"]
        if value is not None and value != "uncertain":
            flag(value, f"{key} fire_label")
        if row["small_fire_label"] is not None and flag(row["small_fire_label"], "small_fire_label") and value != 1:
            raise ValueError(f"{key}: 小火标签须对应确认有火")
        if row["fire_with_light"] is not None and flag(row["fire_with_light"], "fire_with_light") and value != 1:
            raise ValueError(f"{key}: 火灯同框须对应确认有火")
        light_type = row["light_attribution"]
        if light_type is not None and (not isinstance(light_type, str) or not light_type.strip()):
            raise ValueError(f"{key}: light_attribution 须为非空字符串或 null")
        if value == 1 and data[key]["event_id"] is None:
            raise ValueError(f"{key}: 确认真火缺少事件 ID")
    return source, labels


def light_false_alarm(label):
    return label["fire_label"] == 0 and label["light_attribution"] is not None


def summarized(items):
    components = sorted({row["capture_component"] for row in items})
    events = sorted({row["event_id"] for row in items if row["event_id"] is not None})
    cameras = sorted({(row["source"], row["camera_id"]) for row in items})
    return {
        "images": len(items),
        "capture_components": components, "capture_component_count": len(components),
        "fire_event_ids": events, "fire_event_count": len(events),
        "source_cameras": cameras, "source_camera_count": len(cameras),
        "by_imaging_type": dict(sorted(Counter(row["imaging_type"] for row in items).items())),
    }


def categorized(data, labels):
    pairs = [(row, labels[key]) for key, row in data.items()]
    return {
        "all": summarized([row for row, _ in pairs]),
        "fire": summarized([row for row, label in pairs if label["fire_label"] == 1]),
        "small_fire": summarized([row for row, label in pairs if label["small_fire_label"] == 1]),
        "fire_with_light": summarized([row for row, label in pairs if label["fire_with_light"] == 1]),
        "no_fire": summarized([row for row, label in pairs if label["fire_label"] == 0]),
        "light_false_alarm": summarized([row for row, label in pairs if light_false_alarm(label)]),
        "uncertain": summarized([row for row, label in pairs if label["fire_label"] in (None, "uncertain")]),
    }


def coverage(args, out):
    receipt, data = load_light(args.light)
    if receipt["anchor"]:
        raise ValueError("历史锚点不可计入新组 R0 覆盖")
    label_lock, labels = load_labels(args.labels, args.labels_sha256, data)
    c_scope = {key: row for key, row in data.items() if protectable(row)}
    a_scope = {key: row for key, row in data.items()
               if row["p_original"] >= 0.90 and row["gray_fraction"] >= 0.98}
    c_counts = categorized(c_scope, labels)
    write_json(out / "coverage.json", {
        "all": categorized(data, labels), "C_withdrawn": c_counts, "A_eligible": categorized(a_scope, labels),
        "C_fire_events_ge_2": len(c_counts["fire"]["fire_event_ids"]) >= 2,
        "C_light_sources_or_cameras_ge_2": len(c_counts["light_false_alarm"]["source_cameras"]) >= 2,
        "C_fire_with_light_covered": c_counts["fire_with_light"]["images"] > 0,
    })
    pass_receipt(out, "coverage", members=len(data), light_receipt=signature(args.light / "receipt.json"),
                 labels=label_lock, n3_outputs_read=False)


def n3(args, out):
    light_receipt, data = load_light(args.light)
    coverage_lock = None
    if not light_receipt["anchor"]:
        if args.approved_r0 is None:
            raise ValueError("新组须提供已核对的 R0 覆盖回执目录")
        checked = bound_stage(args.approved_r0, "coverage")
        if verified(checked["light_receipt"]) != (args.light / "receipt.json").resolve():
            raise ValueError("R0 覆盖回执对应另一批光源输入")
        coverage_lock = signature(args.approved_r0 / "receipt.json")
    lock = read_n3_lock()
    live_paths = {name: pinned(Path(lock["paths"][name]), lock["hashes"][name]) for name in
                  ("extract_code", "protect_code", "n3_protocol", "environment_lock",
                   *(f"weight_seed{seed}" for seed in SEEDS))}
    sys.path.insert(0, str(LEGACY / "scripts"))
    import c_n3_extract as extract
    import c_n3_protect as rule
    import cv2
    import numpy as np
    import PIL
    import torch
    import ultralytics

    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "ultralytics": ultralytics.__version__, "cv2": cv2.__version__, "numpy": np.__version__,
           "pillow": PIL.__version__, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
           "tf32_cudnn": torch.backends.cudnn.allow_tf32}
    expected_env = ("3.11.0", "2.11.0+cu128", "12.8", "8.4.78", "4.13.0", "2.4.4", "12.2.0", False, False)
    if tuple(env.values()) != expected_env or not torch.cuda.is_available():
        raise ValueError(f"N3 环境与冻结值不符: {env}")
    env["device"] = torch.cuda.get_device_name(0)
    env["cudnn"] = torch.backends.cudnn.version()

    subset = [{**row, "source_group": row["capture_component"], "source_subgroup": row["source"],
               "baseline_visual": 1, "baseline_light_only": 0}
              for row in data.values() if protectable(row)]
    manifest_path = out / "n3_manifest.jsonl"
    write_rows(manifest_path, subset)
    subset_index = indexed(subset, "N3 入口")
    frozen_subset = signature(manifest_path)
    by_seed = {}
    times = []
    peaks = []
    error_count = 0
    errors = out / "n3_errors.jsonl"
    with errors.open("x", encoding="utf-8", newline="\n") as error_log:
        for seed, expected in extract.SEEDS:
            per_seed = out / f"seed_{seed}.jsonl"
            if subset:
                weight = extract.WEIGHTS / f"seed{seed}.pt"
                pinned(weight, expected)
                model = extract.YOLO(str(weight), task="detect")
                if str(model.names.get(0, "")).lower() != "fire":
                    raise ValueError(f"seed {seed}: 类 0 不是 fire")
                for entry in subset:
                    try:
                        extract.run_seed(model, [entry], per_seed, seed)
                    except Exception as error:
                        error_log.write(json.dumps({**identity(entry), "seed": seed, "status": "error",
                                                    "error": str(error)}, ensure_ascii=False) + "\n")
                        error_log.flush()
                        error_count += 1
                del model
                torch.cuda.empty_cache()
            if not per_seed.exists():
                per_seed.touch(exist_ok=False)
            seed_rows = indexed(rows(per_seed), f"N3 seed {seed}")
            if not error_count:
                joined(subset_index, seed_rows, f"N3 seed {seed}")
            for entry in seed_rows.values():
                if entry["status"] != "ok" or entry["seed"] != seed:
                    raise ValueError(f"seed 回执行状态错误: {entry['image_id']}")
                times.append(entry["seconds"])
                peaks.append(entry["peak_cuda_allocated_mib"])
            by_seed[seed] = seed_rows
    if error_count:
        raise RuntimeError(f"{error_count} 次逐图 N3 推理失败，详见 {errors}")
    verified(frozen_subset)
    all_boxes, decisions = [], []
    for key, row in data.items():
        result = {**row, "C": row["light"], "n3_status": "not_triggered",
                  "n3_reason": "not_withdrawn", "pair_detail": None}
        if key in subset_index:
            seeds = [{"seed": seed, "boxes": by_seed[seed][key]["boxes"]} for seed in SEEDS]
            extraction = {**identity(row), "width": row["width"], "height": row["height"],
                   "highest_view_box": row["highest_view_box"], "seeds": seeds}
            all_boxes.append(extraction)
            pred, reason, detail = rule.evaluate_record(extraction)
            result.update(C=pred, n3_reason=reason, pair_detail=detail,
                          n3_status="ok" if any(item["boxes"] for item in seeds) else "ok_no_boxes")
            draw_overlay(row, seeds, detail.get("chosen"), out / "overlays" / f"{len(all_boxes):03d}.png")
            result["overlay"] = f"overlays/{len(all_boxes):03d}.png"
        decisions.append(result)
    write_rows(out / "n3_boxes.jsonl", all_boxes)
    write_rows(out / "C_predictions.jsonl", decisions)
    pass_receipt(out, "n3", members=len(data), eligible=len(subset), anchor=light_receipt["anchor"],
                 light_receipt=signature(args.light / "receipt.json"), coverage_receipt=coverage_lock,
                 manifest=frozen_subset, frozen_rule=lock["rule"], reference=signature(N3_LOCK),
                 frozen_paths=live_paths, environment=env, forwards=len(times),
                 forward_seconds=round(sum(times), 3), peak_cuda_allocated_mib=max(peaks, default=0),
                 labels_read=False)


def draw_overlay(row, seeds, chosen, path):
    from PIL import Image, ImageDraw, ImageOps
    image_path = Path(row["absolute_path"])
    pinned(image_path, row["image_sha256"])
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    stroke = max(1, round(min(image.size) / 450))
    def box(coords, color, width=stroke):
        draw.rectangle(coords, outline=color, width=width)

    for component in row["bright_components"]:
        box(component["box"], "#FFFFFF")
    for detection in row["light_detections"]:
        if detection["kind"] == "light":
            box(detection["box"], "#D27AFF")
    box(row["highest_view_box"], "#4FE06C")
    colors = dict(zip(SEEDS, ("#FF5151", "#42C9FF", "#FFDA52")))
    for entry in seeds:
        for candidate in entry["boxes"]:
            if candidate["conf"] >= 0.25:
                box(candidate["xyxy"], colors[entry["seed"]])
    if chosen:
        for seed, field in zip(chosen["seeds"], ("first_box", "second_box")):
            box(chosen[field], colors[seed], stroke + 2)
    path.parent.mkdir(exist_ok=True)
    image.save(path)


def metrics(items, scheme):
    counts = dict(tp=0, fp=0, fn=0, tn=0)
    small_n = small_hits = 0
    for row in items:
        truth = row["fire_label"]
        if truth not in (0, 1):
            continue
        prediction = row[scheme]
        counts[{(1, 1): "tp", (0, 1): "fp", (1, 0): "fn", (0, 0): "tn"}[truth, prediction]] += 1
        if row["small_fire_label"] == 1:
            small_n += 1
            small_hits += prediction
    tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
    return {**counts, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "recall": tp / (tp + fn) if tp + fn else None, "small_hits": small_hits, "small_total": small_n}


def grouped(items, field):
    counts = Counter(row[field] for row in items)
    return [{"group": name, "images": count} for name, count in sorted(counts.items(), key=lambda item: str(item[0]))]


def compact(row):
    return {**identity(row), **{field: row[field] for field in (
        *META, "absolute_path", "p_original", "highest_view_index", "highest_view_box",
        "light_status", "light_reasons", "n3_status", "n3_reason", "pair_detail",
        "fire_label", "small_fire_label", "fire_with_light", "light_attribution")},
        "overlay": row.get("overlay")}


def evaluate(args, out):
    n3_receipt = bound_stage(args.n3, "n3")
    if n3_receipt["anchor"] or n3_receipt["coverage_receipt"] is None:
        raise ValueError("历史锚点不可计入新组评估")
    coverage_receipt = read_json(verified(n3_receipt["coverage_receipt"]))
    verify_outputs(coverage_receipt)
    light_receipt = verified(n3_receipt["light_receipt"])
    _, light_rows = load_light(light_receipt.parent)
    data = checked_rows(args.n3 / "C_predictions.jsonl", light_rows, "C 逐图")
    label_path = verified(coverage_receipt["labels"])
    label_lock, labels = load_labels(label_path, coverage_receipt["labels"]["sha256"], data)
    schemes = ["pure_055", "highest", "light", "C"]
    a_source = None
    if args.a is not None:
        if args.a_sha256 is None:
            raise ValueError("A 逐图须提供冻结 SHA")
        a_source = pinned(args.a, args.a_sha256)
        a_rows = checked_rows(args.a, data, "A 逐图")
        for key, row in data.items():
            a = a_rows[key]
            fields = [field for field in ("candidate_prediction", "prediction") if field in a]
            if not fields:
                raise ValueError(f"{key}: A 缺少逐图判定")
            values = {flag(a[field], f"{key} A {field}") for field in fields}
            if len(values) != 1:
                raise ValueError(f"{key}: A 逐图判定字段冲突")
            row["A"] = values.pop()
            if "baseline_prediction" in a and flag(a["baseline_prediction"], "A baseline") != row["pure_055"]:
                raise ValueError(f"{key}: A 与 C 的纯 0.55 基线不一致")
        schemes.insert(-1, "A")
    items = [{**row, **{field: labels[key][field] for field in
                       ("fire_label", "small_fire_label", "fire_with_light", "light_attribution")}}
             for key, row in data.items()]
    scope = [row for row in items if protectable(row)]
    rescued = [row for row in scope if row["C"] == 1 and row["fire_label"] == 1]
    putback = [row for row in scope if row["C"] == 1 and light_false_alarm(row)]
    other_fp = [row for row in scope if row["C"] == 1 and row["fire_label"] == 0 and not light_false_alarm(row)]
    uncertain = [row for row in items if row["fire_label"] in (None, "uncertain")]
    not_rescued = [row for row in scope if row["C"] == 0 and row["fire_label"] == 1]
    for name, table in (("rescued_fire", rescued), ("putback_light", putback), ("other_restored_false_alarm", other_fp),
                        ("uncertain", uncertain), ("missed_protectable_fire", not_rescued)):
        write_rows(out / f"{name}.jsonl", map(compact, table))
    components = {}
    for group in sorted({row["capture_component"] for row in items}):
        local = [row for row in items if row["capture_component"] == group]
        components[group] = {scheme: metrics(local, scheme) for scheme in schemes}
    by_imaging = {}
    for imaging_type in sorted({row["imaging_type"] for row in items}):
        local = [row for row in items if row["imaging_type"] == imaging_type]
        by_imaging[imaging_type] = {scheme: metrics(local, scheme) for scheme in schemes}
    highest_metrics = metrics(items, "highest")
    c_metrics = metrics(items, "C")
    event_counts = grouped(rescued, "event_id")
    paired = [{**identity(row), "capture_component": row["capture_component"], "fire_label": row["fire_label"],
               "small_fire_label": row["small_fire_label"], **{name: row[name] for name in schemes}}
              for row in items]
    write_rows(out / "paired_predictions.jsonl", paired)
    light_total = sum(light_false_alarm(row) for row in scope)
    write_json(out / "metrics.json", {
        "all": {scheme: metrics(items, scheme) for scheme in schemes},
        "C_withdrawn": {scheme: metrics(scope, scheme) for scheme in schemes},
        "by_capture_component": components, "by_imaging_type": by_imaging, "uncertain_images": len(uncertain),
        "rescued_fire": len(rescued), "rescued_fire_by_event": event_counts,
        "rescued_small_fire": sum(row["small_fire_label"] == 1 for row in rescued),
        "putback_light": len(putback), "putback_light_denominator": light_total,
        "putback_light_rate": len(putback) / light_total if light_total else None,
        "putback_by_source_camera": [
            {"source": source, "camera_id": camera, "images": count}
            for (source, camera), count in sorted(
                Counter((row["source"], row["camera_id"]) for row in putback).items())],
        "other_restored_false_alarm": len(other_fp),
        "mechanism_multiple_events": len(event_counts) >= 2,
        "C_above_highest_f1": None if c_metrics["f1"] is None or highest_metrics["f1"] is None
        else c_metrics["f1"] > highest_metrics["f1"],
        "highest_small_fire_lost": [row["image_id"] for row in items
                                   if row["small_fire_label"] == 1 and row["highest"] == 1 and row["C"] == 0],
        "A_available": a_source is not None,
    })
    pass_receipt(out, "evaluate", members=len(items), inputs={
        "n3_receipt": signature(args.n3 / "receipt.json"), "labels": label_lock, "A": a_source})


def check_anchors(args, out):
    light_receipt, light_rows = load_light(args.light)
    n3_receipt = bound_stage(args.n3, "n3")
    if not light_receipt["anchor"] or not n3_receipt["anchor"] or set(light_rows) != set(ANCHORS):
        raise ValueError("必须用两张历史锚点")
    if verified(n3_receipt["light_receipt"]) != (args.light / "receipt.json").resolve():
        raise ValueError("N3 回执对应另一组光源结果")
    lock = read_n3_lock()
    originals = {name: pinned(Path(lock["paths"][name]), lock["hashes"][name])
                 for name in ("light_result", "boxes", "predictions")}
    old_light = read_json(verified(originals["light_result"]))
    old_boxes = indexed(rows(verified(originals["boxes"])), "历史提框")
    old_pairs = indexed(rows(verified(originals["predictions"])), "历史配对")
    new_boxes = indexed(rows(args.n3 / "n3_boxes.jsonl"), "新锚点提框")
    pairs = checked_rows(args.n3 / "C_predictions.jsonl", light_rows, "新锚点保护")
    detector_rows = rows(args.light / "light_boxes.jsonl")
    single_light = {}
    single_boxes = {}
    single_n3_paths = {}
    for light_dir, n3_dir in args.single:
        single_receipt, data = load_light(light_dir)
        n3_single = bound_stage(n3_dir, "n3")
        if not single_receipt["anchor"] or not n3_single["anchor"] or len(data) != 1:
            raise ValueError("单图回放每组必须只有一张历史锚点")
        if verified(n3_single["light_receipt"]) != (light_dir / "receipt.json").resolve():
            raise ValueError("单图 N3 回执对应另一组光源结果")
        key = next(iter(data))
        if key in single_light:
            raise ValueError(f"单图锚点重复: {key}")
        single_light.update(data)
        single_boxes.update(indexed(rows(n3_dir / "n3_boxes.jsonl"), "单图提框"))
        single_n3_paths[key] = signature(n3_dir / "receipt.json")
    joined(light_rows, single_light, "单图光源")
    joined(new_boxes, single_boxes, "单图 N3")
    summary = []
    for key, (group, _, _) in ANCHORS.items():
        old = old_light["groups"][group]["rows"][key]
        light_row = light_rows[key]
        pair, old_pair = pairs[key], old_pairs[key]
        if light_row["gray_fraction"] < 0.98 and key == "C0017":
            raise ValueError("真火锚点未达冻结灰度条件")
        if not (light_row["pure_055"] == old["visual"] == 1
                and light_row["light"] == old["light_only_prompt"] == 0
                and light_row["light_reasons"] == old["light_only_reasons"]
                and light_row["highest"] == old["hsv"]
                and identity(pair) == identity(old_pair) == identity(old_boxes[key])
                and pair["C"] == old_pair["candidate_prediction"] == 1
                and pair["n3_reason"] == old_pair["reason"]
                and pair["pair_detail"] == old_pair["pair_detail"]
                and new_boxes[key]["seeds"] == old_boxes[key]["seeds"]
                and single_light[key] == light_row and single_boxes[key] == new_boxes[key]):
            raise ValueError(f"锚点回放决策、逐框或单图/目录一致性失败: {key}")
        existing_path = LIGHT_REF / f"{group}_只查光源检测框_20261124.jsonl"
        originals[f"light_boxes_{group}"] = signature(existing_path)
        existing = [row for row in rows(existing_path) if row["image_id"] == key]
        fresh = [row for row in detector_rows if row["image_id"] == key]
        strip_time = lambda frames: [{field: value for field, value in frame.items() if field != "seconds"}
                                     for frame in frames]
        if strip_time(existing) != strip_time(fresh):
            raise ValueError(f"冻结 Grounding DINO 逐框不一致: {key}")
        summary.append({
            **identity(pair), "truth": old["truth"], "p": pair["p_original"],
            "gray_fraction": pair["gray_fraction"], "pure_055": pair["pure_055"],
            "highest": pair["highest"], "light": pair["light"], "C": pair["C"],
            "detector_views": len(fresh), "n3_iou": pair["pair_detail"]["chosen"]["iou"],
            "grounding_boxes_equal": True, "n3_boxes_equal": True, "single_equals_directory": True,
        })
    write_json(out / "anchors.json", summary)
    pass_receipt(out, "check_anchors", historical_only=True, inputs={
        **originals, "light": signature(args.light / "receipt.json"), "n3": signature(args.n3 / "receipt.json"),
        "single": single_n3_paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("anchor-input", anchor_input), ("light", light), ("coverage", coverage),
                          ("n3", n3), ("evaluate", evaluate), ("check-anchors", check_anchors)):
        task = commands.add_parser(name)
        task.add_argument("--out", required=True, type=Path)
        task.set_defaults(handler=handler)
        if name == "anchor-input":
            task.add_argument("--ids", nargs="+", choices=ANCHORS)
        if name == "light":
            task.add_argument("--anchor-input", type=Path)
            task.add_argument("--manifest", type=Path)
            task.add_argument("--manifest-sha256")
            task.add_argument("--members", type=int)
            task.add_argument("--visual", type=Path)
            task.add_argument("--visual-sha256")
            task.add_argument("--image-root", type=Path)
        if name in ("coverage", "n3", "check-anchors"):
            task.add_argument("--light", required=True, type=Path)
        if name == "coverage":
            task.add_argument("--labels", required=True, type=Path)
            task.add_argument("--labels-sha256", required=True)
        if name == "n3":
            task.add_argument("--approved-r0", type=Path)
        if name in ("evaluate", "check-anchors"):
            task.add_argument("--n3", required=True, type=Path)
        if name == "evaluate":
            task.add_argument("--a", type=Path)
            task.add_argument("--a-sha256")
        if name == "check-anchors":
            task.add_argument("--single", required=True, action="append", nargs=2, type=Path,
                              metavar=("LIGHT_DIR", "N3_DIR"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    try:
        args.handler(args, out)
    except Exception as error:
        write_json(out / "failure.json", {
            "status": "error", "stage": args.command, "message": str(error), "traceback": traceback.format_exc(),
            "elapsed_seconds": round(perf_counter() - started, 3), "adapter": signature(Path(__file__)),
            "arguments": sys.argv[1:],
        })
        raise


if __name__ == "__main__":
    main()

