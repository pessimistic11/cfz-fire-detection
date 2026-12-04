"""Fixed six-image diagnostic. Compare N3 on the full image and one existing view."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CROSS = ROOT / "A_C跨场景验证_20261124"
FROZEN = ROOT / "三路免训练实验_20261124/C_N3保护/scripts"
BATCHES = (
    (CROSS / "C/R0_anchors_02/both/n3", {"C0017": 1, "D724": 0}),
    (CROSS / "C/诊断暂存35_01/n3", {"T004": 1, "T013": 1, "T014": 1}),
    (CROSS / "补样批次_02_20261124/C/P201_N3_01", {"P201": 1}),
)


def main():
    sys.path.insert(0, str(FROZEN))
    import c_n3_extract as extract
    import c_n3_protect as protect
    import numpy as np
    import torch
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError("Frozen N3 inference requires CUDA")
    output = Path(sys.argv[1]).resolve()
    if output.exists():
        raise FileExistsError(output)

    cases = {}
    cached_rows = {}
    source_hashes = {}
    mode = sys.argv[2] if len(sys.argv) > 2 else "anchors"
    if mode == "archive":
        directory = FROZEN.parent / "out"
        label_root = ROOT / "光源定位复判实施_20261124/C"
        label_paths = [label_root / name / "private_labels/labels.jsonl"
                       for name in ["historical_D", "independent_01"]]
        attached_labels = {}
        for path in label_paths:
            source_hashes[path.relative_to(ROOT).as_posix()] = extract.sha256_file(path)
            for row in extract.read_jsonl(path):
                if row["image_id"] in attached_labels:
                    raise ValueError(f"duplicate label {row['image_id']}")
                attached_labels[row["image_id"]] = row
        historical_manifest = directory / "C_N3输入清单_20261124.jsonl"
        members = extract.read_jsonl(historical_manifest)
        if len(members) != 25 or len({row["image_id"] for row in members}) != 25:
            raise ValueError("archival comparison must use all 25 frozen inputs")
        batches = [(directory, {row["image_id"]: attached_labels[row["image_id"]]["fire_label"]
                                for row in members})]
    elif mode == "anchors":
        batches = BATCHES
    else:
        raise ValueError(f"unknown input mode: {mode}")
    for directory, labels in batches:
        if mode == "archive":
            manifest = historical_manifest
            cache = directory / "C_N3三种子火焰框_20261124.jsonl"
        else:
            manifest = directory / "n3_manifest.jsonl"
            cache = directory / "n3_boxes.jsonl"
        for p in [manifest, cache]:
            source_hashes[p.relative_to(ROOT).as_posix()] = extract.sha256_file(p)
        previous = {row["image_id"]: row for row in extract.read_jsonl(cache)}
        inputs = {row["image_id"]: row for row in extract.read_jsonl(manifest)}
        for case_id, label in labels.items():
            row, old = inputs[case_id], previous[case_id]
            path = Path(row["absolute_path"])
            digest = extract.sha256_file(path)
            if digest != row["image_sha256"] or digest != old["image_sha256"]:
                raise ValueError(f"{case_id}: input identity mismatch")
            if row["highest_view_box"] != old["highest_view_box"]:
                raise ValueError(f"{case_id}: ROI mismatch")
            if mode == "archive":
                if attached_labels[case_id]["image_sha256"] != digest or label not in (0, 1):
                    raise ValueError(f"{case_id}: label identity mismatch")
            pure = row.get("pure_055", row.get("baseline_visual"))
            light = row.get("light", row.get("baseline_light_only"))
            if pure != 1 or light != 0:
                raise ValueError(f"{case_id}: outside the C diagnostic population")
            bgr, (width, height) = extract.decode_bgr(path)
            x1, y1, x2, y2 = row["highest_view_box"]
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"{case_id}: invalid original-image ROI")
            cases[case_id] = {
                "fire_label": label,
                "image_sha256": digest,
                "image_path": str(path),
                "size": [width, height],
                "source_group": row["source_group"],
                "raw_score": row["p_original"],
                "light_prediction": light,
                "light_reasons": row.get("light_reasons"),
                "highest_view_box": [x1, y1, x2, y2],
                "full": {"seeds": []},
                "crop": {"seeds": []},
                "bgr": bgr,
            }
            cached_rows[case_id] = old

    weight_hashes = {}
    wall_start = time.perf_counter()
    for seed, expected_sha in extract.SEEDS:
        weight = extract.WEIGHTS / f"seed{seed}.pt"
        digest = extract.sha256_file(weight)
        if digest != expected_sha:
            raise ValueError(f"seed {seed}: frozen weight SHA mismatch")
        weight_hashes[seed] = digest
        model = extract.YOLO(str(weight))
        for case_id, case in cases.items():
            x1, y1, x2, y2 = case["highest_view_box"]
            source = case["bgr"]
            view = np.ascontiguousarray(source[y1:y2, x1:x2])
            for arm, bgr, (dx, dy) in [("full", source, (0, 0)), ("crop", view, (x1, y1))]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = model.predict(source=bgr, **extract.PREDICT)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                if len(result) != 1:
                    raise RuntimeError(f"{case_id}: expected exactly one image result")
                boxes = extract.detections(result[0])
                for box in boxes:
                    box["xyxy"] = [v + shift for v, shift in zip(box["xyxy"], [dx, dy, dx, dy])]
                case[arm]["seeds"].append({"seed": seed, "boxes": boxes, "seconds": seconds})
        del model
        print(f"seed {seed}: {len(cases) * 2} image forwards", flush=True)

    for case_id, case in cases.items():
        del case["bgr"]
        old = cached_rows[case_id]
        image_box = case["highest_view_box"]
        old_result, old_reason, old_detail = protect.evaluate_record(old)
        for arm in ["full", "crop"]:
            record = case[arm]
            result, reason, detail = protect.evaluate_record({
                "image_id": case_id, "highest_view_box": image_box, "seeds": record["seeds"],
            })
            record.update({"restore": result, "reason": reason, "detail": detail})
            record["max_conf_per_seed"] = [
                max((b["conf"] for b in s["boxes"]), default=None) for s in record["seeds"]
            ]
            record["eligible_per_seed"] = [
                sum(b["conf"] >= protect.CONF_MIN for b in s["boxes"]) for s in record["seeds"]
            ]
        new_result, new_reason = case["full"]["restore"], case["full"]["reason"]
        if (new_result, new_reason) != (old_result, old_reason):
            raise RuntimeError(f"{case_id}: frozen full-image decision or reason differs")
        case["cached_full"] = {
            "restore": old_result, "reason": old_reason, "detail": old_detail,
            "per_seed_box_counts": [len(s["boxes"]) for s in old["seeds"]],
            "raw_boxes_reproduced_exactly": all(
                a["seed"] == b["seed"] and a["boxes"] == b["boxes"]
                for a, b in zip(case["full"]["seeds"], old["seeds"], strict=True)
            ),
        }
        print(case_id, new_result, "->", case["crop"]["restore"], flush=True)

    receipt = {
        "input_mode": mode,
        "scope": "Six selected mechanism anchors or the entire historical C trigger population. Labels describe outcomes only. No training or threshold sweep.",
        "change": "Full EXIF-corrected input vs exact pre-existing highest-score bbox crop, with ROI boxes translated back to original XYXY.",
        "gpu": torch.cuda.get_device_name(0),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "executed_image_forwards": len(cases) * len(extract.SEEDS) * 2,
        "elapsed_seconds": time.perf_counter() - wall_start,
        "frozen_thresholds": {"box_conf_min": protect.CONF_MIN, "pair_iou_min": protect.IOU_MIN},
        "settings": extract.PREDICT,
        "source_hashes": source_hashes,
        "weight_sha256": weight_hashes,
        "self_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_code_sha256": {
            module.__name__: extract.sha256_file(module.__file__) for module in [extract, protect]
        },
        "cases": cases,
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
