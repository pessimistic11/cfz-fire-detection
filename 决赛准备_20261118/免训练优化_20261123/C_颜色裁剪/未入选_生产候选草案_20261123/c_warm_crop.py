"""Frozen deterministic warm-colour crop geometry for the C / H2 candidate.

All constants below are copied verbatim from
`决赛准备_20261118/决赛免训练优化并行任务书_20261123.md`, section
`C 颜色裁剪小火补判` item 1.  They were sealed before this round's coverage
or model results were inspected and form a single version for the round.

The module is deliberately dependency-free beyond numpy/Pillow so the same
bytes can run in the frozen production environment.
"""
import hashlib
import math

import numpy as np
from PIL import Image, ImageOps

GEOMETRY = {
    "version": "C_H2_geometry_20261123",
    "hsv_warm": {"h_max": 32, "h_min_high": 250, "s_min": 64, "v_min": 96},
    "min_region_pixels": 4,
    "connectivity": 8,
    "crop_side_multiplier": 4,
    "crop_side_short_min_ratio": {"numerator": 8, "denominator": 100},
    "crop_side_short_max_ratio": {"numerator": 28, "denominator": 100},
    "iou_skip_threshold": 0.65,
    "max_crops": 2,
    "image_decode": "PIL exif_transpose then convert('RGB'); HSV from convert('HSV') 0-255 scale",
}


def module_sha256():
    with open(__file__, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def load_rgb(path):
    with Image.open(path, formats=["JPEG", "PNG"]) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def warm_mask(image):
    """Boolean mask of warm pixels on the Pillow HSV 0-255 scale."""
    hsv = np.asarray(image.convert("HSV"))
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    warm = GEOMETRY["hsv_warm"]
    return ((hue <= warm["h_max"]) | (hue >= warm["h_min_high"])) & (
        saturation >= warm["s_min"]) & (value >= warm["v_min"])


def _row_runs(row):
    """Half-open [start, end) runs of True in one row."""
    padded = np.zeros(row.size + 2, dtype=np.int8)
    padded[1:-1] = row
    diff = np.diff(padded)
    return np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)


def regions(mask):
    """8-connected warm regions of at least `min_region_pixels` pixels.

    Returns a list sorted by (-pixel_count, top, left, width, height,
    first_row, first_col), exactly the fixed order of the task book.
    """
    height, width = mask.shape
    parent = []
    union_pairs = []
    starts_all, ends_all, rows_all = [], [], []
    prev_starts = prev_ends = None
    prev_base = 0
    for y in range(height):
        starts, ends = _row_runs(mask[y])
        base = len(parent)
        parent.extend(range(base, base + int(starts.size)))
        starts_all.append(starts)
        ends_all.append(ends)
        rows_all.append(np.full(starts.size, y, dtype=np.int32))
        if prev_starts is not None and starts.size and prev_starts.size:
            # prev run [a,b) touches cur run [c,d) under 8-connectivity
            # iff a <= d and c <= b  (half-open intervals).
            i0 = np.searchsorted(prev_ends, starts, side="left")
            i1 = np.searchsorted(prev_starts, ends, side="right")
            counts = np.maximum(0, i1 - i0)
            total = int(counts.sum())
            if total:
                cur_index = np.repeat(np.arange(starts.size), counts)
                first = np.repeat(i0, counts)
                offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
                union_pairs.append(np.stack(
                    [base + cur_index, prev_base + first + offsets], axis=1))
        prev_starts, prev_ends, prev_base = starts, ends, base
    total_runs = len(parent)
    if total_runs == 0:
        return []

    parent = np.asarray(parent, dtype=np.int64)
    if union_pairs:
        pairs = np.concatenate(union_pairs, axis=0)
    else:
        pairs = np.empty((0, 2), dtype=np.int64)

    # Path-halving union-find; pair counts on real photos stay in the
    # thousands per image, so a Python loop is adequate and deterministic.
    def find(node):
        root = node
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    for left, right in pairs:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            if root_left < root_right:
                parent[root_right] = root_left
            else:
                parent[root_left] = root_right

    starts = np.concatenate(starts_all)
    ends = np.concatenate(ends_all)
    rows = np.concatenate(rows_all)
    roots = np.fromiter((find(i) for i in range(total_runs)), dtype=np.int64,
                        count=total_runs)

    stats = {}
    for index in range(total_runs):
        root = int(roots[index])
        start = int(starts[index])
        end = int(ends[index])
        row = int(rows[index])
        record = stats.get(root)
        if record is None:
            stats[root] = {
                "pixels": end - start,
                "top": row,
                "left": start,
                "bottom": row + 1,
                "right": end,
                "first_row": row,
                "first_col": start,
            }
        else:
            record["pixels"] += end - start
            record["top"] = min(record["top"], row)
            record["bottom"] = max(record["bottom"], row + 1)
            record["left"] = min(record["left"], start)
            record["right"] = max(record["right"], end)
            # Runs are visited row-major, so the first pixel never changes.

    minimum = GEOMETRY["min_region_pixels"]
    kept = [record for record in stats.values() if record["pixels"] >= minimum]
    for record in kept:
        record["width"] = record["right"] - record["left"]
        record["height"] = record["bottom"] - record["top"]
    kept.sort(key=lambda r: (-r["pixels"], r["top"], r["left"], r["width"],
                             r["height"], r["first_row"], r["first_col"]))
    return kept


def _square_side(region, width, height):
    short = min(width, height)
    lower = -(-GEOMETRY["crop_side_short_min_ratio"]["numerator"] * short
              // GEOMETRY["crop_side_short_min_ratio"]["denominator"])
    upper = -(-GEOMETRY["crop_side_short_max_ratio"]["numerator"] * short
              // GEOMETRY["crop_side_short_max_ratio"]["denominator"])
    longest = max(region["width"], region["height"])
    return max(lower, min(GEOMETRY["crop_side_multiplier"] * longest, upper))


def _iou(first, second):
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (area_first + area_second - intersection)


def select_crops(width, height, region_list):
    """Deterministic up to two context crops, or [] when none is admissible."""
    selected = []
    for region in region_list:
        if len(selected) >= GEOMETRY["max_crops"]:
            break
        side = _square_side(region, width, height)
        if side <= 0:
            continue
        left = (region["left"] + region["right"] - side) // 2
        top = (region["top"] + region["bottom"] - side) // 2
        left = min(max(left, 0), width - side)
        top = min(max(top, 0), height - side)
        box = (left, top, left + side, top + side)
        # Discard crops that cannot contain the region once moved in bounds.
        if not (box[0] <= region["left"] and box[1] <= region["top"]
                and box[2] >= region["right"] and box[3] >= region["bottom"]):
            continue
        if any(_iou(box, existing["box"]) > GEOMETRY["iou_skip_threshold"]
               for existing in selected):
            continue
        selected.append({
            "box": list(box),
            "side": side,
            "region_pixels": region["pixels"],
            "region_box": [region["left"], region["top"],
                           region["right"], region["bottom"]],
        })
    return selected


def analyze(path):
    """Full deterministic geometry record for one image file."""
    image = load_rgb(path)
    width, height = image.size
    mask = warm_mask(image)
    region_list = regions(mask)
    crops = select_crops(width, height, region_list)
    for crop in crops:
        crop["side_over_short"] = crop["side"] / min(width, height)
        crop["original_pixels_per_model_pixel"] = crop["side"] / 384
        crop["area_fraction"] = (crop["side"] ** 2) / (width * height)
    return {
        "width": width,
        "height": height,
        "warm_pixels": int(np.count_nonzero(mask)),
        "regions_total": len(region_list),
        "regions_ge_min": len(region_list),
        "candidate_count": len(crops),
        "candidates": crops,
    }


if __name__ == "__main__":
    import sys
    print(module_sha256())
    if len(sys.argv) > 1:
        import json
        print(json.dumps(analyze(sys.argv[1]), ensure_ascii=False, indent=1))
