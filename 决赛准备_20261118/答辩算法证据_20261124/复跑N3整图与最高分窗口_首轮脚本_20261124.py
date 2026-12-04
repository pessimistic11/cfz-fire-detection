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
    for directory, labels in BATCHES:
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
            if row["pure_055"] != 1 or row["light"] != 0:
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
                "raw_score": row["p_original"],
                "light_prediction": row["light"],
                "light_reasons": row["light_reasons"],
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
        print(f"seed {seed}: 12 image forwards", flush=True)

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
        "scope": "Six selected historical/mechanism anchors. Labels describe outcomes only. No training or threshold sweep.",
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
