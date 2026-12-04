"""Check frozen N3 box agreement after the same highlight-only image transform."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "答辩算法证据_20261124"
C_CODE = ROOT / "三路免训练实验_20261124/C_N3保护/scripts"
A_CODE = ROOT / "三路免训练实验_20261124/A_高光压缩/scripts"


def main():
    sys.path[:0] = [str(C_CODE), str(A_CODE)]
    import c_n3_extract as extract
    import c_n3_protect as protect
    import a20_highlight_rule_20261124 as highlight
    import numpy as np
    import torch
    from PIL import Image

    paths = [
        OLD / "N3全触发集窗口对照实跑_20261124.json",
        OLD / "N3窗口对照实跑_20261124.json",
    ]
    output = HERE / "C_压光后空间保护对照_20261125.json"
    if output.exists():
        raise FileExistsError(output)
    previous = {}
    for path in paths:
        loaded = json.loads(path.read_text(encoding="utf-8"))["cases"]
        for case_id, row in loaded.items():
            known = previous.get(case_id)
            if known is not None:
                if known["image_sha256"] != row["image_sha256"] or [
                    seed["boxes"] for seed in known["full"]["seeds"]
                ] != [seed["boxes"] for seed in row["full"]["seeds"]]:
                    raise ValueError(f"{case_id}: conflicting stored original detections")
                continue
            previous[case_id] = row
    if len(previous) != 29:
        raise ValueError("Expected 29 unique original IDs")
    if len({rec["image_sha256"] for rec in previous.values()}) != len(previous):
        raise ValueError("Unexpected duplicate image identity")

    cases = {}
    changed_bgr = {}
    for case_id, prior in previous.items():
        path = Path(prior["image_path"])
        if not prior["cached_full"]["raw_boxes_reproduced_exactly"] or prior["light_prediction"] != 0:
            raise ValueError(f"{case_id}: original arm does not match frozen eligibility")
        if extract.sha256_file(path) != prior["image_sha256"]:
            raise ValueError(f"{case_id}: image identity mismatch")
        bgr, size = extract.decode_bgr(path)
        if list(size) != prior["size"]:
            raise ValueError(f"{case_id}: image geometry mismatch")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        altered, fraction = highlight.tonemap(Image.fromarray(rgb))
        toned = np.asarray(altered, dtype=np.uint8)
        changed = int(np.any(toned != rgb, axis=2).sum())
        raw = prior["full"]
        group = prior.get("source_group")
        if group is None:
            group = {"T004": "flamet_diagnostic", "T013": "flamet_diagnostic",
                     "T014": "flamet_diagnostic", "P201": "tf1770_case"}[case_id]
        cases[case_id] = {
            "id": case_id, "group": group, "fire_label": prior["fire_label"],
            "image_sha256": prior["image_sha256"], "image_path": str(path),
            "highest_view_box": prior["highest_view_box"],
            "bright_fraction": fraction, "changed_pixels": changed,
            "raw": {"restore": raw["restore"], "reason": raw["reason"], "detail": raw["detail"]},
            "processed_seeds": [] if changed else raw["seeds"],
        }
        if changed:
            changed_bgr[case_id] = np.ascontiguousarray(toned[:, :, ::-1])

    begin = time.perf_counter()
    weights = {}
    for seed, frozen_sha in extract.SEEDS:
        path = extract.WEIGHTS / f"seed{seed}.pt"
        digest = extract.sha256_file(path)
        if digest != frozen_sha:
            raise ValueError(f"{seed}: weight mismatch")
        weights[seed] = digest
        model = extract.YOLO(str(path))
        for case_id, bgr in changed_bgr.items():
            detections = model.predict(source=bgr, **extract.PREDICT)
            if len(detections) != 1:
                raise RuntimeError(f"{case_id}: expected a single result")
            cases[case_id]["processed_seeds"].append({
                "seed": seed, "boxes": extract.detections(detections[0]),
            })
        del model
        print(f"seed {seed}: {len(changed_bgr)} effective forwards", flush=True)

    for case_id, case in cases.items():
        restore, reason, detail = protect.evaluate_record({
            "image_id": case_id, "highest_view_box": case["highest_view_box"],
            "seeds": case["processed_seeds"],
        })
        case["processed"] = {"restore": restore, "reason": reason, "detail": detail}
        case["dual_restore"] = int(case["raw"]["restore"] and restore)
        if restore != case["raw"]["restore"]:
            print(case_id, case["fire_label"], case["raw"]["restore"], "->", restore,
                  reason, flush=True)
    groups = {}
    for group in sorted({r["group"] for r in cases.values()}):
        members = [r for r in cases.values() if r["group"] == group]
        counts = {}
        for key, predictions in [
            ("raw", [r["raw"]["restore"] for r in members]),
            ("processed", [r["processed"]["restore"] for r in members]),
            ("dual", [r["dual_restore"] for r in members]),
        ]:
            count = Counter((r["fire_label"], p) for r, p in zip(members, predictions, strict=True))
            counts[key] = {"fire_restored": count[1, 1], "fire_total": count[1, 1] + count[1, 0],
                           "false_restored": count[0, 1], "false_total": count[0, 1] + count[0, 0]}
        groups[group] = counts
    paths += [Path(extract.__file__), Path(protect.__file__), Path(highlight.__file__),
              HERE / "实验口径_20261125.md", Path(__file__)]
    with output.open("x", encoding="utf-8") as file:
        json.dump({
            "scope": "Mechanism diagnostic on all known 29 distinct stored C trigger cases.",
            "weight_sha256": weights,
            "sources_sha256": {str(p): extract.sha256_file(p) for p in paths},
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "case_count": len(cases),
            "new_forwards": len(changed_bgr) * len(extract.SEEDS),
            "elapsed_seconds": time.perf_counter() - begin,
            "groups": groups, "cases": cases,
        }, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
