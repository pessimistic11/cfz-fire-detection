"""Check the legacy color predicate and scoring in a freshly installed environment."""
import argparse
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from 运行候选自测_20261124 import DATA, ENTRY, IMAGE_DIR, PACKAGE, predictions, read, sha, write


def verify_color(out, oracle):
    sys.path.insert(0, str(ENTRY.parent))
    from decision_rule_20261124 import predict_fire

    spec = importlib.util.spec_from_file_location("archived_red_rule", oracle)
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    samples = {
        "no_color": Image.new("L", (16, 19), 128),
        "blue": Image.new("RGB", (17, 19), (0, 0, 255)),
        "dim_red": Image.new("RGB", (17, 19), (79, 0, 0)),
        "one_red": Image.new("RGB", (31, 21), (0, 0, 0)),
    }
    samples["one_red"].putpixel((30, 20), (255, 0, 0))
    for hue in (0, 10, 11, 169, 170, 179):
        for saturation, value in ((255, 255), (79, 255), (80, 255), (255, 79), (255, 80)):
            hsv = np.array([[[hue, saturation, value]]], dtype=np.uint8)
            samples[f"h{hue}_s{saturation}_v{value}"] = Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    checks = 0
    for name, image in samples.items():
        file = out / f"{name}.png"
        image.save(file)
        with Image.open(file) as decoded:
            expected = int(archived.red_pixels_rgb(ImageOps.exif_transpose(decoded).convert("RGB")) >= 1)
        if predict_fire(math.nextafter(0.963, -math.inf), file) != 0 or predict_fire(0.963, file) != expected:
            raise ValueError(f"阈值边界或原色彩条件不一致：{name}")
        checks += 2
    for name, expected in (("one_red", 1), ("no_color", 0), ("dim_red", 0), ("blue", 0)):
        if predict_fire(0.963, out / f"{name}.png") != expected:
            raise ValueError(f"基本颜色逻辑错误：{name}")
        checks += 1
    for score in (math.nan, math.inf, 1.1):
        try:
            predict_fire(score, out / "one_red.png")
        except ValueError:
            checks += 1
        else:
            raise ValueError("无效模型分数未被拒绝")
    return checks


def verify_renamed(out, raw_run):
    def run(args, target, names):
        output = out / f"{target}.json"
        environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"}
        result = subprocess.run([sys.executable, "-B", str(ENTRY), *args, "--output", str(output)],
                                cwd=PACKAGE, env=environment, check=True, capture_output=True,
                                encoding="utf-8", timeout=240)
        (out / f"{target}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        return predictions(output, names)

    manifest = read(DATA / "自测图片清单_20261118.json")
    rows = sorted(manifest["images"], key=lambda row: row["path"])
    examples = {}
    for index, row in enumerate(rows, 1):
        name = row["path"]
        path = raw_run / "calls" / f"{index:03d}"
        successful = [found for found in path.glob("*/receipt.json") if read(found)["pass"] is True]
        if not successful:
            break
        if len(successful) != 1:
            raise ValueError(f"发现重复的成功回执：{name}")
        receipt = read(successful[0])
        output = raw_run / receipt["output_path"]
        if sha(output) != receipt["output_sha256"]:
            raise ValueError(f"样例输出 SHA-256 不匹配：{name}")
        label = predictions(output, {name})[name]
        examples.setdefault(label, name)
        if set(examples) == {0, 1}:
            break
    if set(examples) != {0, 1}:
        raise ValueError("正负验收样例尚未就绪")
    paths = [examples[0], examples[1]]
    original = {name: label for label, name in examples.items()}
    image_tree = out / "renamed_images"
    image_tree.mkdir()
    expected = {}
    for name, stem in zip(paths, ("zeta", "alpha"), strict=True):
        new = f"sub/{stem}{Path(name).suffix}"
        destination = image_tree / new
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(IMAGE_DIR / name, destination)
        expected[new] = original[name]
    member = next(name for name, label in expected.items() if label == 1)
    labels = run(["directory", "--images", str(image_tree)], "directory", set(expected))
    single = run(["single", "--image", str(image_tree / member), "--image-root", str(image_tree)], "single", {member})
    if labels != expected or single != {member: expected[member]}:
        raise ValueError("独立复装或文件改名/有子目录的推理结果发生变化")
    return {"directory_samples": len(labels), "single_samples": 1, "relabeling": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-color-rule", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    color = out / "color_samples"
    color.mkdir(parents=True)
    checks = verify_color(color, args.archive_color_rule)
    renamed = verify_renamed(out, args.run)
    report = {"pass": True, "color_checks": checks, "opencv": cv2.__version__,
              "legacy_color_source_sha256": sha(args.archive_color_rule), **renamed}
    write(out / "receipt.json", report)
    print(report)


if __name__ == "__main__":
    main()
