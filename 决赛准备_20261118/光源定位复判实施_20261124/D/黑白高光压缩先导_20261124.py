"""Compare the frozen visual score before and after a fixed highlight compression."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent / "打榜最高版候选_20261124/提交材料_20261118"
SOURCE = ROOT / "D/只在黑白高分图复判_20261124.json"
sys.path.insert(0, str(PACKAGE / "01-代码"))
from visual_inference_20261118 import VisualInference


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def compressor(image):
    rgb = np.asarray(image, dtype=np.uint8)
    brightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bright = brightness > 200
    ratio = (200.0 + 0.4*(brightness[bright]-200.0))/brightness[bright]
    transformed = rgb.copy()
    transformed[bright] = np.rint(rgb[bright]*ratio[:, None]).astype(np.uint8)
    return Image.fromarray(transformed), float(bright.mean())


def main():
    controls = json.loads(SOURCE.read_text(encoding="utf-8"))["groups"]
    checksum = PACKAGE / "03-运行说明/SHA256SUMS_20261118.txt"
    locked = {relative: value for value, relative in (line.split("  ", 1) for line in
              checksum.read_text(encoding="utf-8").splitlines())}
    bindings = {relative: value for relative, value in locked.items()
                if relative.startswith("02-权重/") or relative == "01-代码/visual_inference_20261118.py"}
    if len(bindings) != 5 or any(sha(PACKAGE/path) != digest for path, digest in bindings.items()):
        raise ValueError("Frozen visual source or weights differ")
    groups = {
        "historical_D": ("A_D284_recheck.jsonl", Path("F:/AI/离线火情规则研究_1200张_20261123")),
        "independent_49": ("A_C49_recheck.jsonl", ROOT/"C/independent_01"),
    }
    engine = VisualInference(PACKAGE / "02-权重")
    results = []
    with tempfile.TemporaryDirectory(prefix="cfz_highlights_") as scratch:
        toned = Path(scratch) / "toned.png"
        for name, (evidence_file, root) in groups.items():
            evidence = {row["image_id"]:row for row in jsonl(ROOT/"A/R1_b_handoff_01"/evidence_file)}
            for key, old in controls[name]["slice"].items():
                record = evidence[key]
                source = root / record["path"]
                if sha(source) != record["image_sha256"]:
                    raise ValueError(f"Original image changed: {key}")
                original_score = engine.score(source)
                if abs(original_score - old["score"]) > 1e-12:
                    raise ValueError(f"Original score changed: {key}, {original_score} vs {old['score']}")
                with Image.open(source, formats=["JPEG", "PNG"]) as original:
                    transformed, changed_fraction = compressor(ImageOps.exif_transpose(original).convert("RGB"))
                transformed.save(toned)
                retest = engine.score(toned)
                results.append({"group": name, "id": key, "image_sha256": record["image_sha256"],
                                "truth": old["truth"], "original_score": original_score,
                                "changed_fraction": changed_fraction, "compressed_score": retest,
                                "delta": retest-original_score, "compressed_is_fire": int(retest >= .55)})
            print(f"{name}: {len(controls[name]['slice'])} completed", flush=True)
    if len(results) != 25:
        raise ValueError("Unexpected audit membership")
    stats = {}
    for y, label in ((0,"historical_fp"), (1,"independent_true_fire")):
        items = [row for row in results if row["truth"] == y]
        stats[label] = {"count": len(items), "median_delta": statistics.median(row["delta"] for row in items),
                        "below_original_threshold": [row["id"] for row in items if not row["compressed_is_fire"]],
                        "score_decreased": sum(row["delta"]<0 for row in items),
                        "range_after_compression": [min(row["compressed_score"] for row in items),
                                                    max(row["compressed_score"] for row in items)]}
    with (ROOT/"D/黑白高光压缩先导_20261124.json").open("x", encoding="utf-8") as result:
        json.dump({"scope": "small retrospective mechanism check; no threshold fitting",
                   "tone_map": "Y>200: Y'=200+0.4*(Y-200); scale RGB preserving color ratios",
                   "source_sha256": sha(SOURCE), "visual_bindings": bindings,
                   "stats": stats, "rows": results}, result, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
