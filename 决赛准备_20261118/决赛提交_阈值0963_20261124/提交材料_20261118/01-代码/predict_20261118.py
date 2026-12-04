"""CFZ algorithm 1 finals: offline, independent inference for each image."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from decision_rule_20261124 import predict_fire
from visual_inference_20261118 import VisualInference


WEIGHTS = Path(__file__).resolve().parent.parent / "02-权重"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_inputs(args):
    if args.mode == "single":
        path = args.image.resolve(strict=True)
        root = args.image_root.resolve(strict=True) if args.image_root else path.parent
        if not root.is_dir() or not path.is_relative_to(root):
            raise ValueError("图片必须位于有效的 --image-root 目录中")
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"输入必须是 JPG、JPEG 或 PNG 文件：{path}")
        return [(path.relative_to(root).as_posix(), path)]

    root = args.images.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"--images 必须是目录：{root}")

    def raise_walk_error(error):
        raise error

    images = []
    for current, folders, files in os.walk(root, onerror=raise_walk_error, followlinks=False):
        directory = Path(current)
        for name in folders:
            child = directory / name
            if child.is_symlink() or child.resolve(strict=True) != child:
                raise ValueError(f"图片目录中存在目录链接：{child}")
        for name in files:
            child = directory / name
            if child.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not child.is_file() or child.is_symlink() or child.resolve(strict=True) != child:
                raise ValueError(f"图片路径必须是普通文件：{child}")
            images.append((child.relative_to(root).as_posix(), child))
    if not images:
        raise ValueError(f"图片目录中没有 JPG、JPEG 或 PNG：{root}")
    if len({key.casefold() for key, _ in images}) != len(images):
        raise ValueError("存在仅大小写不同的图片相对路径")
    return sorted(images)


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=".predictions_", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump({"predictions": predictions}, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        if path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    single = modes.add_parser("single", help="对一张图片独立推理")
    single.add_argument("--image", required=True, type=Path)
    single.add_argument("--image-root", type=Path, help="输出相对路径的基准，默认图片所在目录")
    directory = modes.add_parser("directory", help="递归遍历目录，逐张独立推理")
    directory.add_argument("--images", required=True, type=Path)
    for mode in (single, directory):
        mode.add_argument("--output", required=True, type=Path, help="新的 UTF-8 JSON 输出路径")
    args = parser.parse_args()
    try:
        started = time.perf_counter()
        output = args.output.resolve()
        if output.suffix.lower() != ".json" or output.exists():
            raise ValueError("--output 必须是尚不存在的 .json 文件")
        inputs = image_inputs(args)
        model = VisualInference(WEIGHTS)
        predictions = {}
        for key, image in inputs:
            try:
                score = model.score(image)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError("无效模型分数")
                predictions[key] = predict_fire(score, image)
            except Exception as error:
                raise RuntimeError(f"推理失败（{key}）：{error}") from error
        write_predictions(output, predictions)
        elapsed = round(time.perf_counter() - started, 3)
        print(json.dumps({"images": len(predictions), "fire": sum(predictions.values()),
                          "safe": len(predictions) - sum(predictions.values()), "seconds": elapsed,
                          "peak_cuda_reserved_mib": round(model.peak_reserved_mib(), 1)}, ensure_ascii=False))
    except Exception as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
