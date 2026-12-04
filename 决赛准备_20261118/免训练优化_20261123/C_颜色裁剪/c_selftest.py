"""Self-checks for the frozen C geometry: independent CCL reference and determinism."""
import json
import os
import shutil
import sys
import tempfile
from collections import deque
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import c_warm_crop


def reference_regions(mask):
    """Naive 8-neighbour BFS labelling, independent of the run-based path."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    found = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            queue = deque([(y, x)])
            seen[y, x] = True
            pixels = 0
            top = bottom = y
            left = right = x
            first_row = first_col = None
            while queue:
                cy, cx = queue.popleft()
                pixels += 1
                if first_row is None:
                    first_row, first_col = cy, cx
                top = min(top, cy)
                bottom = max(bottom, cy + 1)
                left = min(left, cx)
                right = max(right, cx + 1)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if (0 <= ny < height and 0 <= nx < width
                                and mask[ny, nx] and not seen[ny, nx]):
                            seen[ny, nx] = True
                            queue.append((ny, nx))
            if pixels >= c_warm_crop.GEOMETRY["min_region_pixels"]:
                found.append({"pixels": pixels, "top": top, "left": left,
                              "bottom": bottom, "right": right,
                              "width": right - left, "height": bottom - top,
                              "first_row": first_row, "first_col": first_col})
    found.sort(key=lambda r: (-r["pixels"], r["top"], r["left"], r["width"],
                              r["height"], r["first_row"], r["first_col"]))
    return found


def test_components():
    rng = np.random.default_rng(20261123)
    cases = 0
    for trial in range(60):
        height = int(rng.integers(8, 34))
        width = int(rng.integers(8, 34))
        density = float(rng.uniform(0.02, 0.65))
        mask = rng.random((height, width)) < density
        if trial % 7 == 0:
            mask[:] = False
            mask[rng.integers(0, height - 1), rng.integers(0, width - 1)] = True
        got = c_warm_crop.regions(mask)
        want = reference_regions(mask)
        assert len(got) == len(want), (trial, len(got), len(want))
        for a, b in zip(got, want):
            for key in ("pixels", "top", "left", "bottom", "right",
                        "width", "height", "first_row", "first_col"):
                assert a[key] == b[key], (trial, key, a[key], b[key])
        cases += 1
    return cases


def test_determinism(paths):
    records = []
    for path in paths:
        first = c_warm_crop.analyze(path)
        second = c_warm_crop.analyze(path)
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True), path
        records.append(first)
    return records


def test_path_independence(paths):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for index, path in enumerate(paths):
            copied = root / f"renamed_{index:04d}.jpg"
            shutil.copyfile(path, copied)
            assert (json.dumps(c_warm_crop.analyze(path), sort_keys=True)
                    == json.dumps(c_warm_crop.analyze(copied), sort_keys=True)), path
    return len(paths)


def test_crop_rules(records):
    for record in records:
        width, height = record["width"], record["height"]
        boxes = []
        for crop in record["candidates"]:
            x0, y0, x1, y1 = crop["box"]
            assert x1 - x0 == x1 - x0 == crop["side"] == y1 - y0
            assert 0 <= x0 and 0 <= y0 and x1 <= width and y1 <= height
            rx0, ry0, rx1, ry1 = crop["region_box"]
            assert x0 <= rx0 and y0 <= ry0 and x1 >= rx1 and y1 >= ry1
            boxes.append(crop["box"])
        assert len(boxes) <= c_warm_crop.GEOMETRY["max_crops"]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert c_warm_crop._iou(boxes[i], boxes[j]) <= \
                    c_warm_crop.GEOMETRY["iou_skip_threshold"]
    return len(records)


if __name__ == "__main__":
    image_dir = Path("F:/AI/离线火情规则研究_1200张_20261123/原图/调参")
    sample = [image_dir / name for name in
              ("D001.jpg", "D002.jpg", "D050.jpg", "D200.jpg", "D400.jpg",
               "D600.jpg", "D800.jpg")]
    sample = [p for p in sample if p.exists()]
    components = test_components()
    records = test_determinism(sample)
    renamed = test_path_independence(sample)
    rule_checked = test_crop_rules(records)
    print(json.dumps({
        "module_sha256": c_warm_crop.module_sha256(),
        "synthetic_ccl_cases": components,
        "deterministic_images": len(records),
        "path_independent_images": renamed,
        "crop_rule_checked_images": rule_checked,
        "sample_candidate_counts": {p.name: r["candidate_count"]
                                    for p, r in zip(sample, records)},
    }, ensure_ascii=False, indent=1))
