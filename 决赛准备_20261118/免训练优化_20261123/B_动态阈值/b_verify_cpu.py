"""Verify chroma and threshold determinism on synthetic and local original inputs."""
from collections import Counter
from fractions import Fraction
import math
from pathlib import Path
import shutil
import tempfile
import time

from PIL import Image, ImageOps, UnidentifiedImageError

import b_features
from b_features import read_jsonl, sha256, write_json
from b_analyze import exact_ratios, fit, research_metrics
from b_threshold import DELTAS, T0, chroma, label, predict_h1, raised_threshold


HERE = Path(__file__).resolve().parent


def scalar_chroma(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    stride = max(1, math.ceil(max(image.size) / 160))
    grid = [image.getpixel((x, y)) for y in range(0, image.height, stride)
            for x in range(0, image.width, stride)]
    count = sum(max(pixel) - min(pixel) >= 24 for pixel in grid)
    return count, len(grid), count / len(grid), count / len(grid) >= 0.10


def check_examples(root):
    names = ("color-boundary", "pixel-below", "fraction-below", "exif", "gray")
    paths = [root / (name + ".png") for name in names]
    for path, colorful, channel in zip(paths[:3], (16, 16, 15), (24, 23, 24), strict=True):
        image = Image.new("RGB", (16, 10), (10, 10, 10))
        for i in range(colorful):
            image.putpixel((i, 0), (10, 10 + channel, 10))
        image.save(path)
    image = Image.new("RGB", (161, 8), (20, 20, 20))
    for i in range(161):
        image.putpixel((i, 7), (20, 44, 20))
    tags = Image.Exif()
    tags[274] = 6
    image.save(paths[3], exif=tags)
    Image.new("L", (160, 20), 55).save(paths[4])
    values = [chroma(path) for path in paths]
    assert [item["clearly_colorful"] for item in values] == [True, False, False, True, False]
    assert [item["colorful_pixels"] for item in values[:3]] == [16, 0, 15]
    assert (values[3]["width"], values[3]["height"], values[3]["stride"]) == (8, 161, 2)
    assert values[4]["stride"] == 1
    return paths


def check_policy(paths, root):
    color, gray = paths[0], paths[-1]
    for threshold in (0.0, T0, 0.5, 1.0, math.nextafter(1.0, math.inf)):
        assert raised_threshold(threshold, 0.0) == threshold
        for delta in DELTAS:
            moved = raised_threshold(threshold, delta)
            assert moved >= threshold
            for score in (0.0, max(0, min(1, threshold)), max(0, min(1, moved)), 1.0):
                baseline = label(score, threshold, 0, False, "H0")
                assert label(score, threshold, delta, False, "H1") == baseline
                assert label(score, threshold, delta, True, "H1") <= baseline
                assert predict_h1(color, score, threshold, delta) == label(score, threshold, delta, True, "H1")
                assert predict_h1(gray, score, threshold, delta) == baseline
    moved = raised_threshold(T0, 0.25)
    assert predict_h1(color, T0, T0, 0.25) == 0
    assert predict_h1(gray, T0, T0, 0.25) == 1
    assert predict_h1(color, math.nextafter(moved, 0), T0, 0.25) == 0
    assert predict_h1(color, moved, T0, 0.25) == 1
    broken = root / "broken.png"
    broken.write_bytes(b"unreadable image")
    try:
        predict_h1(broken, T0, T0, 0.25)
    except UnidentifiedImageError:
        pass
    else:
        raise AssertionError("Bad image did not raise")
    try:
        chroma(root / "missing.png")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing image did not raise")


def check_weighting():
    rows = [
        {"score": 0.9, "clearly_colorful": False, "fire_label": 1,
         "label_source": "human", "small_fire_label": 1, "weight": Fraction(1)},
        {"score": T0, "clearly_colorful": True, "fire_label": 0,
         "label_source": "human", "small_fire_label": None, "weight": Fraction(577, 66)},
        {"score": T0, "clearly_colorful": False, "fire_label": 0,
         "label_source": "ai_only", "small_fire_label": None, "weight": None},
        {"score": T0, "clearly_colorful": True, "fire_label": "uncertain",
         "label_source": "human", "small_fire_label": None, "weight": None},
    ]
    stats, key = research_metrics(rows, [1, 1, 1, 1])
    assert key == (Fraction(132, 709), Fraction(1), Fraction(1, 2))
    assert stats["uncertain_fire_excluded"] == 1
    assert fit(rows, T0, "H1", research=True)[0] == 0.25
    assert fit(rows, T0, "BU", research=True)[0] == 0.25
    assert exact_ratios({"tp": 0, "fp": 0, "fn": 1, "tn": 0})[:2] == (Fraction(0), Fraction(0))


def check_originals(root):
    verified = {}
    for scope, source, file in (
        ("official", b_features.TRAIN, b_features.TRAIN_FEATURES),
        ("research", b_features.LEADERBOARD, b_features.RESEARCH_FEATURES),
    ):
        rows = read_jsonl(HERE / file)
        selected = {}
        for row in rows:
            stratum = (row["fold"], row["label"]) if scope == "official" else (row["split"],)
            selected.setdefault((*stratum, row["clearly_colorful"]), row)
        check_dir = root / scope
        check_dir.mkdir()
        for i, row in reversed(list(enumerate(selected.values()))):
            path = source / row["path"]
            copied = check_dir / f"renamed_{i:02d}{path.suffix}"
            shutil.copyfile(path, copied)
            assert sha256(copied) == row["image_sha256"]
            features = chroma(copied)
            assert all(row[key] == value for key, value in features.items())
            assert (features["colorful_pixels"], features["sampled_pixels"],
                    features["color_fraction"], features["clearly_colorful"]) == scalar_chroma(path)
            assert predict_h1(copied, T0, T0, 1.0) == int(not row["clearly_colorful"])
        groups = Counter((str(row.get("fold", row.get("split"))), row["clearly_colorful"]) for row in rows)
        size_unknown = sum(row.get("label") == 1 and row.get("small_fire_label") is None for row in rows)
        verified[scope] = {"n": len(rows), "renamed_and_reordered_matches": len(selected),
                           "groups": {f"{group}/{color}": n for (group, color), n in sorted(groups.items())},
                           "small_fire_n": sum(row.get("small_fire_label") == 1 for row in rows),
                           "fire_size_unknown_n": size_unknown,
                           "sha256": sha256(HERE / file)}
    return verified


def main():
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".b_verify_") as temporary:
        root = Path(temporary)
        examples = check_examples(root)
        check_policy(examples, root)
        check_weighting()
        result = check_originals(root)
    report = {"status": "PASS", "synthetic_images": len(examples),
              "checks": ["pixel and fraction boundary", "EXIF orientation", "gray source",
                         "per-image independence", "probability endpoints", "inclusive threshold",
                         "logit offset", "missing/bad image", "weighted F1", "tie-break"],
              "originals": result, "seconds": round(time.perf_counter() - started, 3)}
    write_json(HERE / "B_CPU确定性核验_20261123.json", report)
    print(report)


if __name__ == "__main__":
    main()

