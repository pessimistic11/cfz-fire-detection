"""CFZ algorithm 1 finals, H2 candidate: offline, independent inference per image.

Same CLI contract as the frozen `predict_20261118.py`; the only difference is the
label function (frozen H0 21-view label plus at most two sealed warm-colour crop
views, see `visual_inference_h2_20261123.py`).  Images that H0 already labels 1
are never re-examined, so the candidate can only add 0 -> 1.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from visual_inference_h2_20261123 import H2Inference


WEIGHTS = Path(__file__).resolve().parent.parent / "02-权重"
CONFIG = Path(__file__).resolve().parent / "h2_config_20261123.json"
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


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=".predictions_", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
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
        mode.add_argument("--evidence", type=Path,
                          help="可选：逐图决策证据的 JSON 输出路径")
    args = parser.parse_args()
    try:
        started = time.perf_counter()
        output = args.output.resolve()
        if output.suffix.lower() != ".json" or output.exists():
            raise ValueError("--output 必须是尚不存在的 .json 文件")
        evidence_path = None
        if args.evidence is not None:
            evidence_path = args.evidence.resolve()
            if evidence_path.suffix.lower() != ".json" or evidence_path.exists():
                raise ValueError("--evidence 必须是尚不存在的 .json 文件")
        inputs = image_inputs(args)
        model = H2Inference(WEIGHTS, CONFIG)
        predictions = {}
        evidence = {}
        for key, image in inputs:
            try:
                label, record = model.decide(image)
                if label not in (0, 1):
                    raise ValueError("无效模型判定")
                predictions[key] = label
                evidence[key] = record
            except Exception as error:
                raise RuntimeError(f"推理失败（{key}）：{error}") from error
        write_json(output, {"predictions": predictions})
        if evidence_path is not None:
            write_json(evidence_path, evidence)
        elapsed = round(time.perf_counter() - started, 3)
        print(json.dumps({"images": len(predictions), "fire": sum(predictions.values()),
                          "safe": len(predictions) - sum(predictions.values()), "seconds": elapsed,
                          "kappa": model.kappa,
                          "peak_cuda_reserved_mib": round(model.base.peak_reserved_mib(), 1)},
                         ensure_ascii=False))
    except Exception as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
