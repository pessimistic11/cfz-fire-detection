"""把采集方的暂存字段对齐 C 路输入，同步保存原始文件 SHA。"""
import argparse
from pathlib import Path

from c_cross_scene import (
    checked_rows, flag, identity, indexed, manifest_rows, pass_receipt,
    pinned, rows, verified, write_rows,
)


def normalize_manifest(row):
    manifest = {**row}
    for name, alias in (("capture_component", "source_group"), ("source", "source_group"),
                        ("camera_id", "camera"), ("imaging_type", "imaging")):
        if name not in manifest:
            manifest[name] = row[alias]
    return manifest


def normalize_labels(row):
    cooccurrence = "fire_with_light" if "fire_with_light" in row else "fire_with_lit_light"
    light = row["light_attribution"]
    return {
        **identity(row),
        "fire_label": row["fire_label"], "small_fire_label": row["small_fire_label"],
        "fire_with_light": None if row[cooccurrence] is None else flag(row[cooccurrence], cooccurrence),
        "light_attribution": None if isinstance(light, str) and light.strip().lower() == "none" else light,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("blind", "labels"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    inputs = {"source": pinned(args.input, args.sha256)}
    if args.kind == "blind":
        adapted = [normalize_manifest(row) for row in rows(args.input)]
    else:
        if args.manifest is None or args.manifest_sha256 is None:
            parser.error("labels 须同时提供已对齐盲清单及其 SHA")
        inputs["manifest"] = pinned(args.manifest, args.manifest_sha256)
        members = manifest_rows(args.manifest)
        adapted = [normalize_labels(row) for row in checked_rows(args.input, members, "采集方人工标签").values()]
    indexed(adapted, args.kind, image_unique=True)
    for item in inputs.values():
        verified(item)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    output = out / ("manifest_blind_20261124.jsonl" if args.kind == "blind" else "labels_20261124.jsonl")
    write_rows(output, adapted)
    if args.kind == "blind":
        manifest_rows(output)
    pass_receipt(out, f"adapt_{args.kind}", inputs=inputs, members=len(adapted))


if __name__ == "__main__":
    main()

