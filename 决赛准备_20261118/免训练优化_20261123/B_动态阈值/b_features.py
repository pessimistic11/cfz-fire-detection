"""Build SHA-verified chroma features with no model loading."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import time

from b_threshold import chroma


AI = Path("F:/AI")
TRAIN = AI / "比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100"
LEADERBOARD = AI / "离线火情规则研究_1200张_20261123"
TRAIN_FEATURES = "B_训练图色度_20261123.jsonl"
RESEARCH_FEATURES = "B_打榜原图色度_20261123.jsonl"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def index(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError(f"Duplicate {key}: {value}")
        result[value] = row
    return result


def write_json(path, items, *, lines=False):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n",
                                     delete=False) as handle:
        temp = Path(handle.name)
        try:
            if lines:
                for item in items:
                    handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(items, handle, ensure_ascii=False, allow_nan=False, indent=2)
                handle.write("\n")
        except BaseException:
            handle.close()
            temp.unlink()
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def training_manifest(root):
    with (root / "official1100_grouped_folds.csv").open(encoding="utf-8-sig", newline="") as handle:
        folds = index(csv.DictReader(handle), "file_name")
    labels = read_json(root / "train_image.json")
    coco = read_json(root / "train_coco.json")
    images = index(coco["images"], "file_name")
    images_by_id = index(images.values(), "id")
    if len(folds) != 1100 or folds.keys() != labels.keys() or folds.keys() != images.keys():
        raise ValueError("Official file memberships disagree")
    fire_categories = {row["id"] for row in coco["categories"] if row["name"] == "fire"}
    if not fire_categories:
        raise ValueError("COCO fire category missing")
    max_fire_area = {}
    for annotation in coco["annotations"]:
        if annotation["category_id"] in fire_categories:
            image_id = annotation["image_id"]
            if image_id not in images_by_id:
                raise ValueError(f"Unknown COCO image: {image_id}")
            _, _, width, height = annotation["bbox"]
            max_fire_area[image_id] = max(max_fire_area.get(image_id, 0), width * height)
    if {int(row["fold"]) for row in folds.values()} != set(range(5)):
        raise ValueError("Expected official folds 0 to 4")
    for name, row in sorted(folds.items()):
        image = images[name]
        label = labels[name]
        if type(label) is not int or label not in (0, 1) or label != int(row["label"]):
            raise ValueError(f"Official labels disagree for {name}")
        area = max_fire_area.get(image["id"])
        relative_area = area / (image["width"] * image["height"]) if area is not None else None
        yield {
            "file_name": name, "path": f"images/{name}", "image_sha256": row["sha256"],
            "label": label, "fold": int(row["fold"]), "source_family": row["source_family"],
            "max_fire_box_fraction": relative_area,
            "small_fire_label": (None if label and relative_area is None
                                 else int(bool(label) and relative_area < 0.0025)),
        }


def research_manifest(root):
    rows = read_json(root / "标注样本清单_1200张_20261123.json")["images"]
    index(rows, "id")
    index(rows, "path")
    split_names = {"调参": "D", "留出": "R"}
    for row in rows:
        yield {"id": row["id"], "split": split_names[row["split"]], "path": row["path"],
               "image_sha256": row["sha256"]}


def make_features(root, rows):
    for row in rows:
        path = root / row["path"]
        if sha256(path) != row["image_sha256"]:
            raise ValueError(f"Image SHA-256 mismatch: {path}")
        yield {**row, **chroma(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("official", "research"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.scope == "official":
        root = args.root or TRAIN
        output = args.output or Path(__file__).with_name(TRAIN_FEATURES)
        rows = list(make_features(root, training_manifest(root)))
    else:
        root = args.root or LEADERBOARD
        output = args.output or Path(__file__).with_name(RESEARCH_FEATURES)
        rows = list(make_features(root, research_manifest(root)))
        if [sum(row["split"] == split for row in rows) for split in ("D", "R")] != [800, 400]:
            raise ValueError("Expected D=800, R=400 in the unlabeled image manifest")
    write_json(output, rows, lines=True)
    print(json.dumps({"images": len(rows), "clearly_colorful": sum(row["clearly_colorful"] for row in rows),
                      "seconds": round(time.perf_counter() - started, 3), "sha256": sha256(output)}))


if __name__ == "__main__":
    main()

