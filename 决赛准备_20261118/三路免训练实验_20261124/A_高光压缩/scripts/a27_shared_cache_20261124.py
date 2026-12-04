"""A27: base 21-view cache for the new independent group + the shared member list.

"One base forward per shared member": D's 1,200 views are already in the previous
round's cache, the 49 external views are in the frozen R1 handoff, and the 9 new
images need their own. This writes the new group's views and then a single list
that points every route at the right cache instead of re-running the model.

Writes:
    out/A_21视图_new_20261124.jsonl
    out/A_共享清单_20261124.jsonl
    out/A_共享清单回执_20261124.json
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
sys.path.insert(0, str(A_ROOT / "scripts"))
from a20_highlight_rule_20261124 import PACKAGE, load_engine, sha256_file  # noqa: E402

NEW = A_ROOT / "new_source"
OUT = A_ROOT / "out"
D_CACHE = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数/out/"
               "A_21视图分数_20261124.jsonl")
R1 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/A/R1_b_handoff_01")


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main():
    manifest = read_jsonl(NEW / "manifest_blind.jsonl")
    VisualInference = load_engine()
    from visual_inference_20261118 import view_boxes, preprocess

    import numpy as np
    import torch
    from PIL import Image, ImageOps

    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    rows = []
    for record in manifest:
        path = NEW / record["path"]
        if sha256_file(path) != record["image_sha256"]:
            raise SystemExit(f"image changed: {record['image_id']}")
        with Image.open(path, formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        boxes = view_boxes(width, height)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(
                    np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(engine.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(v) for v in logits):
            raise ValueError(f"bad views: {record['image_id']}")
        maximum = max(logits)
        score = 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))
        rows.append({
            "id": record["image_id"], "sha256": record["image_sha256"],
            "width": width, "height": height,
            "boxes": [list(box) for box in boxes], "logits": logits,
            "max_logit": maximum, "argmax_index": logits.index(maximum),
            "score": score, "prediction_at_t0": int(score >= 0.55),
        })
    rows.sort(key=lambda row: row["id"])
    out = OUT / "A_21视图_new_20261124.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    d_cache_rows = read_jsonl(D_CACHE)
    d_ids = {row["id"] for row in d_cache_rows}
    c49 = read_jsonl(R1 / "A_C49_recheck.jsonl")
    shared = []
    for row in d_cache_rows:
        if row["id"].startswith("D"):
            shared.append({"image_id": row["id"], "image_sha256": row["sha256"],
                           "source_group": "historical_D",
                           "base_cache": str(D_CACHE), "base_cache_kind": "21 views"})
    for row in c49:
        shared.append({"image_id": row["image_id"], "image_sha256": row["image_sha256"],
                       "source_group": "independent_49",
                       "base_cache": str(R1 / "A_C49_recheck.jsonl"),
                       "base_cache_kind": "p, boxes, logits, frozen H0 decision"})
    for row in rows:
        shared.append({"image_id": row["id"], "image_sha256": row["sha256"],
                       "source_group": "new_independent",
                       "base_cache": str(out), "base_cache_kind": "21 views"})
    (OUT / "A_共享清单_20261124.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in shared), encoding="utf-8")

    receipt = {
        "script": "a27_shared_cache_20261124.py",
        "new_group_views": {"path": str(out), "rows": len(rows),
                            "sha256": sha256_file(out)},
        "shared_members": len(shared),
        "by_group": {group: sum(1 for row in shared if row["source_group"] == group)
                     for group in ("historical_D", "independent_49", "new_independent")},
        "caches": {"historical_D": str(D_CACHE), "independent_49": str(R1 / "A_C49_recheck.jsonl"),
                   "new_independent": str(out)},
        "rule": "each shared member has exactly one base 21-view forward; routes must read "
                "the listed cache instead of re-running the model",
        "seconds": round(time.perf_counter() - started, 3),
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
    }
    (OUT / "A_共享清单回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False)[:500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
