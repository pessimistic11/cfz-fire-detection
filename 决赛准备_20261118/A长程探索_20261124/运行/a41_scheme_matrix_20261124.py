"""A41: run the three frozen schemes (A1, A2, A3) over one member group.

Protocol: 协议/A_方案冻结_20261124.json. This script implements it literally and
refuses to run if the bound code/rule hashes or the protocol file have changed.

Shared across the three schemes:
  entry p >= 0.90 on the original; output decision at 0.55 on the processed image.

  A1  entry chroma = whole image;  compression = whole image
  A2  entry chroma = whole image;  compression = the original argmax box only
  A3  entry chroma = argmax box;   compression = whole image

Only images that enter a scheme are processed. Processed pixel sets are hashed and
identical sets share one forward, so A3 reuses A1 wherever the whole-image
compression is the same. No crop, view-order or threshold search.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118")
LONG = ROOT / "A长程探索_20261124"
PROTOCOL = LONG / "协议" / "A_方案冻结_20261124.json"
CACHE_DIR = LONG / "缓存"
RUN_DIR = LONG / "运行"
PACKAGE = ROOT / "打榜最高版候选_20261124/提交材料_20261118"
RULE = ROOT / "三路免训练实验_20261124/A_高光压缩/scripts/a20_highlight_rule_20261124.py"
STUDY = Path("F:/AI/离线火情规则研究_1200张_20261123")
C49 = ROOT / "光源定位复判实施_20261124/C/independent_01"
NEW35_ROOT = ROOT / "A_C跨场景验证_20261124/数据"
BATCH12 = NEW35_ROOT / "小批12_20261124"
PROBE01 = ROOT / "A_C跨场景验证_20261124/补样批次_02_20261124/数据/探查01"


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_rule():
    import importlib.util
    spec = importlib.util.spec_from_file_location("frozen_highlight_rule", RULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_group(name):
    """Return (members, root) where each member has boxes, logits, p and labels."""
    if name == "study1200":
        manifest = json.loads((STUDY / "打榜策略对照_20261123"
                               / "打榜研究合并标签_1200张_20261123.json")
                              .read_text(encoding="utf-8"))["images"]
        scores = {row["id"]: row for row in read_jsonl(
            ROOT / "多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl")}
        members = []
        for item in manifest:
            cache = scores[item["id"]]
            members.append({
                "id": item["id"], "sha256": item["sha256"], "path": item["path"],
                "split": item["split"], "cluster": item["split"],
                "event": f"historical_{item['split']}",
                "fire_label": item["fire_label"], "small_fire_label": item["small_fire_label"],
                "label_source": item["label_source"],
                "boxes": cache["boxes"], "logits": cache["logits"], "p": cache["score"],
            })
        return members, STUDY, "historical_1200"

    if name == "ind49":
        rows = read_jsonl(ROOT / "光源定位复判实施_20261124/A/R1_b_handoff_01"
                          / "A_C49_recheck.jsonl")
        labels = {row["image_id"]: row for row in read_jsonl(
            C49 / "private_labels" / "labels.jsonl")}
        members = []
        for row in rows:
            label = labels[row["image_id"]]
            members.append({
                "id": row["image_id"], "sha256": row["image_sha256"], "path": row["path"],
                "split": "external_49", "cluster": f"{label['dataset']}:{label['source_unit']}",
                "event": f"{label['dataset']}:{label['source_unit']}",
                "fire_label": label["fire_label"],
                "small_fire_label": label["small_fire_label"],
                "label_source": label.get("label_source"),
                "boxes": row["boxes"], "logits": row["logits"], "p": row["p"],
            })
        return members, C49, "external_49"

    if name == "new35":
        cache = {row["id"]: row for row in read_jsonl(
            ROOT / "A_C跨场景验证_20261124/A/out/A_基础缓存_20261124.jsonl")}
        labels = {row["image_id"]: row for row in read_jsonl(
            NEW35_ROOT / "private_labels_20261124.jsonl")}
        members = []
        for image_id, row in cache.items():
            label = labels[image_id]
            members.append({
                "id": image_id, "sha256": row["sha256"], "path": label["path"],
                "split": "new_35", "cluster": row["source_group"],
                "event": row["event_id"],
                "fire_label": label["fire_label"],
                "small_fire_label": label["small_fire_label"],
                "label_source": label.get("label_source", "visual_review"),
                "boxes": row["boxes"], "logits": row["logits"], "p": row["score"],
            })
        return members, NEW35_ROOT, "new_35"

    if name == "batch12":
        cache = {row["id"]: row for row in read_jsonl(
            ROOT / "A_C跨场景验证_20261124/A/out/A_小批12_基础缓存.jsonl")}
        labels = {row["image_id"]: row for row in read_jsonl(
            BATCH12 / "private_labels.jsonl")}
        c49 = {row["image_sha256"]: row for row in read_jsonl(
            C49 / "private_labels" / "labels.jsonl")}
        members = []
        for image_id, row in cache.items():
            label = labels[image_id]
            reference = c49.get(row["sha256"])
            cluster = reference["source_unit"] if reference else row["source_group"]
            members.append({
                "id": image_id, "sha256": row["sha256"], "path": label["path"],
                "split": "batch_12", "cluster": cluster,
                "event": row["source_group"],
                "fire_label": label["fire_label"],
                "small_fire_label": label["small_fire_label"],
                "label_source": "visual_review",
                "boxes": row["boxes"], "logits": row["logits"], "p": row["score"],
            })
        return members, BATCH12, "batch_12"

    if name == "probe01":
        cache = {row["image_id"]: row for row in read_jsonl(
            ROOT / "A_C跨场景验证_20261124/补样批次_02_20261124/A/探查01"
            / "A_基础缓存_20261124.jsonl")}
        labels = {row["image_id"]: row for row in read_jsonl(
            PROBE01 / "private_labels_20261124.jsonl")}
        manifest = {row["image_id"]: row for row in read_jsonl(
            PROBE01 / "manifest_blind_20261124.jsonl")}
        members = []
        for image_id, row in cache.items():
            label = labels[image_id]
            entry = manifest[image_id]
            members.append({
                "id": image_id, "sha256": row["image_sha256"], "path": entry["path"],
                "split": "probe_01", "cluster": entry["camera_id"],
                "event": entry["event_id"],
                "fire_label": label["fire_label"],
                "small_fire_label": label["small_fire_label"],
                "label_source": label.get("label_source", "visual_review"),
                "boxes": row["boxes"], "logits": row["logits"], "p": row["score"],
            })
        return members, PROBE01, "probe_01"

    raise SystemExit(f"unknown group {name}")


def chroma_fraction(rgb, box=None):
    region = rgb if box is None else rgb[box[1]:box[3], box[0]:box[2]]
    spread = region.max(axis=2).astype(np.int16) - region.min(axis=2).astype(np.int16)
    return float((spread <= 8).mean())


def tonemap_region(rgb, rule, box=None):
    """Apply the frozen map inside the box (or everywhere); return (array, bright px)."""
    out = rgb.copy()
    target = out if box is None else out[box[1]:box[3], box[0]:box[2]]
    gray = rule.gray_u8(target).astype(np.float32)
    bright = gray > 200
    count = int(bright.sum())
    if count == 0:
        return out, 0
    ratio = (200.0 + 0.4 * (gray[bright] - 200.0)) / gray[bright]
    patch = target.copy()
    patch[bright] = np.rint(target[bright] * ratio[:, None]).astype(np.uint8)
    if box is None:
        out = patch
    else:
        out[box[1]:box[3], box[0]:box[2]] = patch
    return out, count


class Scorer:
    def __init__(self, engine, preprocess, view_boxes, torch):
        self.engine = engine
        self.preprocess = preprocess
        self.view_boxes = view_boxes
        self.torch = torch
        self.by_pixels = {}
        self.forwards = 0
        self.per_image_seconds = []

    def score(self, image):
        key = hashlib.sha256(np.asarray(image, dtype=np.uint8).tobytes()).hexdigest()
        if key in self.by_pixels:
            return dict(self.by_pixels[key], reused=True)
        started = time.perf_counter()
        boxes = self.view_boxes(*image.size)
        logits = []
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack(
                    [self.preprocess(image, box)
                     for box in boxes[start:start + 8]])).cuda()
                logits.extend(self.engine.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
            raise ValueError("bad view scores")
        maximum = max(logits)
        p = (1 / (1 + math.exp(-maximum)) if maximum >= 0
             else math.exp(maximum) / (1 + math.exp(maximum)))
        result = {"logits": logits, "max_logit": maximum,
                  "argmax_index": logits.index(maximum), "score": p,
                  "pixel_key": key, "reused": False}
        self.by_pixels[key] = result
        self.forwards += 1
        self.per_image_seconds.append(time.perf_counter() - started)
        return dict(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True,
                        choices=["study1200", "ind49", "new35", "batch12", "probe01"])
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if sha256_file(RULE) != protocol["rule_module"]["sha256"]:
        raise SystemExit("rule module changed since the protocol was frozen")
    if sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py") != protocol["model"]["code_sha256"]:
        raise SystemExit("inference code changed since the protocol was frozen")

    rule = load_rule()
    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch

    members, root, tag = load_group(args.group)
    engine = VisualInference(PACKAGE / "02-权重")
    scorer = Scorer(engine, preprocess, view_boxes, torch)

    started = time.perf_counter()
    rows = []
    for member in members:
        source = root / member["path"]
        if sha256_file(source) != member["sha256"]:
            raise SystemExit(f"image changed: {member['id']}")
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)
        boxes = member["boxes"]
        logits = member["logits"]
        if len(boxes) != 21 or len(logits) != 21:
            raise SystemExit(f"bad cache row: {member['id']}")
        maximum = max(logits)
        if abs((1 / (1 + math.exp(-maximum)) if maximum >= 0
                else math.exp(maximum) / (1 + math.exp(maximum))) - member["p"]) > 1e-15:
            raise SystemExit(f"cached score does not match its logits: {member['id']}")
        argmax = logits.index(maximum)
        box = boxes[argmax]

        whole_low = chroma_fraction(rgb)
        box_low = chroma_fraction(rgb, box)
        entry_common = member["p"] >= protocol["shared"]["entry_p_min"]
        entry_a1 = entry_common and whole_low >= protocol["shared"]["low_chroma_min_fraction"]
        entry_a3 = entry_common and box_low >= protocol["shared"]["low_chroma_min_fraction"]

        row = {
            "id": member["id"], "sha256": member["sha256"], "split": member["split"],
            "cluster": member["cluster"], "event": member["event"],
            "fire_label": member["fire_label"],
            "small_fire_label": member["small_fire_label"],
            "label_source": member["label_source"],
            "p_original": member["p"],
            "whole_low_chroma": round(whole_low, 6),
            "box_low_chroma": round(box_low, 6),
            "argmax_index": argmax, "argmax_box": list(box),
            "entry": {"A1": bool(entry_a1), "A2": bool(entry_a1), "A3": bool(entry_a3)},
            "schemes": {},
        }

        results = {}
        # A1 whole-image compression, shared with A3 by pixel identity
        whole_result = None
        if entry_a1:
            compressed, bright = tonemap_region(rgb, rule)
            scored = scorer.score(Image.fromarray(compressed))
            changed = int((compressed != rgb).any(axis=2).sum())
            whole_result = {"p_compressed": scored["score"], "status": "compressed",
                            "changed_pixels": changed,
                            "changed_fraction": changed / (rgb.shape[0] * rgb.shape[1]),
                            "max_abs_delta": int(np.abs(compressed.astype(np.int16)
                                                        - rgb.astype(np.int16)).max()),
                            "bright_pixels": bright,
                            "argmax_index_after": scored["argmax_index"],
                            "logits_after": scored["logits"],
                            "reused_forward": scored["reused"],
                            "pixel_key": scored["pixel_key"]}
        results["A1"] = whole_result

        # A2 box-only compression
        if entry_a1:
            compressed, bright = tonemap_region(rgb, rule, box)
            if bright == 0:
                results["A2"] = {"p_compressed": member["p"], "status": "no_pixels_changed",
                                 "changed_pixels": 0, "changed_fraction": 0.0,
                                 "max_abs_delta": 0, "bright_pixels": 0,
                                 "argmax_index_after": argmax,
                                 "logits_after": None, "reused_forward": True,
                                 "pixel_key": None}
            else:
                scored = scorer.score(Image.fromarray(compressed))
                changed = int((compressed != rgb).any(axis=2).sum())
                results["A2"] = {"p_compressed": scored["score"], "status": "compressed",
                                 "changed_pixels": changed,
                                 "changed_fraction": changed / (rgb.shape[0] * rgb.shape[1]),
                                 "max_abs_delta": int(np.abs(compressed.astype(np.int16)
                                                             - rgb.astype(np.int16)).max()),
                                 "bright_pixels": bright,
                                 "argmax_index_after": scored["argmax_index"],
                                 "logits_after": scored["logits"],
                                 "reused_forward": scored["reused"],
                                 "pixel_key": scored["pixel_key"]}

        # A3 whole-image compression, entered on the box chroma
        if entry_a3:
            if whole_result is not None:
                results["A3"] = dict(whole_result, reused_from="A1")
            else:
                compressed, bright = tonemap_region(rgb, rule)
                scored = scorer.score(Image.fromarray(compressed))
                changed = int((compressed != rgb).any(axis=2).sum())
                results["A3"] = {"p_compressed": scored["score"], "status": "compressed",
                                 "changed_pixels": changed,
                                 "changed_fraction": changed / (rgb.shape[0] * rgb.shape[1]),
                                 "max_abs_delta": int(np.abs(compressed.astype(np.int16)
                                                             - rgb.astype(np.int16)).max()),
                                 "bright_pixels": bright,
                                 "argmax_index_after": scored["argmax_index"],
                                 "logits_after": scored["logits"],
                                 "reused_forward": scored["reused"],
                                 "pixel_key": scored["pixel_key"],
                                 "reused_from": None}

        for name in ("A1", "A2", "A3"):
            result = results.get(name)
            if result is None:
                row["schemes"][name] = {"entry": False, "status": "not_entered",
                                        "p_compressed": None, "decision": None,
                                        "flip": None}
                continue
            decision = int(result["p_compressed"] >= protocol["shared"]["output_threshold"])
            baseline = int(member["p"] >= protocol["shared"]["output_threshold"])
            row["schemes"][name] = dict(
                result, entry=True, baseline=baseline, decision=decision,
                flip=decision - baseline)
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"  [{len(rows)}/{len(members)}] forwards={scorer.forwards}", flush=True)

    def summarise(rows, scheme):
        entered = [row for row in rows if row["schemes"][scheme]["entry"]]
        compressed = [row for row in entered
                      if row["schemes"][scheme]["status"] == "compressed"]
        flips_down = [row["id"] for row in entered if row["schemes"][scheme]["flip"] == -1]
        flips_up = [row["id"] for row in entered if row["schemes"][scheme]["flip"] == 1]
        by_label = {"fire": 0, "no_fire": 0, "uncertain": 0}
        for row in entered:
            key = ("fire" if row["fire_label"] == 1
                   else "no_fire" if row["fire_label"] == 0 else "uncertain")
            by_label[key] += 1
        return {
            "members": len(rows),
            "entered": len(entered),
            "compressed": len(compressed),
            "no_pixels_changed": len(entered) - len(compressed),
            "dropped_below_055": len(flips_down),
            "new_false_positive_0_to_1": len(flips_up),
            "flips_down_ids": flips_down,
            "flips_up_ids": flips_up,
            "entered_by_label": by_label,
            "entered_clusters": sorted({row["cluster"] for row in entered}),
            "entered_cluster_count": len({row["cluster"] for row in entered}),
            "dropped_by_label": {},
        }

    summary = {"group": tag, "members": len(rows),
               "p_ge_090": sum(1 for row in rows
                               if row["p_original"] >= protocol["shared"]["entry_p_min"]),
               "schemes": {}}
    for scheme in ("A1", "A2", "A3"):
        stats = summarise(rows, scheme)
        dropped = [row for row in rows
                   if row["schemes"][scheme]["entry"] and row["schemes"][scheme]["flip"] == -1]
        stats["dropped_by_label"] = {
            "fire": sum(1 for row in dropped if row["fire_label"] == 1),
            "no_fire": sum(1 for row in dropped if row["fire_label"] == 0),
            "small_fire": sum(1 for row in dropped if row["small_fire_label"] == 1)}
        # decision counts for the whole group
        tp = fp = fn = tn = 0
        for row in rows:
            decision = (row["schemes"][scheme]["decision"]
                        if row["schemes"][scheme]["entry"] else None)
            predicted = (decision if decision is not None
                         else int(row["p_original"] >= protocol["shared"]["output_threshold"]))
            if row["fire_label"] == 1:
                tp += predicted
                fn += 1 - predicted
            elif row["fire_label"] == 0:
                fp += predicted
                tn += 1 - predicted
        stats["confusion"] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
        summary["schemes"][scheme] = stats

    base = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for row in rows:
        predicted = int(row["p_original"] >= protocol["shared"]["output_threshold"])
        if row["fire_label"] == 1:
            base["TP"] += predicted
            base["FN"] += 1 - predicted
        elif row["fire_label"] == 0:
            base["FP"] += predicted
            base["TN"] += 1 - predicted
    summary["baseline_pure_055"] = base

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUN_DIR / f"A_逐图对照_{tag}_20261124.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = RUN_DIR / f"A_方案汇总_{tag}_20261124.json"
    seconds = time.perf_counter() - started
    times = sorted(scorer.per_image_seconds)
    receipt = {
        "script": "a41_scheme_matrix_20261124.py",
        "group": tag,
        "members": len(rows),
        "forwards": scorer.forwards,
        "reused_forwards": (sum(1 for row in rows for scheme in ("A1", "A2", "A3")
                                if row["schemes"][scheme].get("reused_forward"))),
        "seconds": round(seconds, 3),
        "per_forward_seconds": {
            "mean": round(sum(times) / len(times), 3) if times else None,
            "p50": round(times[len(times) // 2], 3) if times else None,
            "p95": round(times[min(len(times) - 1, int(0.95 * len(times)))], 3) if times else None,
            "max": round(times[-1], 3) if times else None},
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
        "protocol_sha256": sha256_file(PROTOCOL),
        "rule_module_sha256": sha256_file(RULE),
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {
            "last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
            "model.safetensors": sha256_file(
                PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0)},
        "output": {"path": str(out_path), "sha256": sha256_file(out_path)},
    }
    summary["receipt"] = receipt
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("group", "members", "p_ge_090",
                                                    "baseline_pure_055")},
                     ensure_ascii=False))
    for scheme in ("A1", "A2", "A3"):
        stats = summary["schemes"][scheme]
        print(scheme, json.dumps({key: stats[key] for key in
                                  ("entered", "compressed", "no_pixels_changed",
                                   "dropped_below_055", "new_false_positive_0_to_1",
                                   "entered_cluster_count", "dropped_by_label",
                                   "confusion")}, ensure_ascii=False))
    print(json.dumps(receipt["per_forward_seconds"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
