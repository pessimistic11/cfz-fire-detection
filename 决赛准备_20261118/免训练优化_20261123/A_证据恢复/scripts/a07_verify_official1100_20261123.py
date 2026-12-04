"""A07: verify the official 1,100 training-side inputs that B needs.

Checks image files against `image_sha256_20261017.json`, the image-level label
table, the COCO boxes, and the grouped fold CSV. Reports fold sizes, source
groups, per-fold fire counts and the near-grayscale note from the round's
earlier screening. Read-only.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100")
OUT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    sha_manifest = json.loads((DATA / "image_sha256_20261017.json").read_text(encoding="utf-8"))
    records = sha_manifest["records"]
    image_labels = json.loads((DATA / "train_image.json").read_text(encoding="utf-8"))
    coco = json.loads((DATA / "train_coco.json").read_text(encoding="utf-8"))

    verified, mismatched, missing = 0, [], []
    for record in records:
        path = DATA / "images" / record["file_name"]
        if not path.is_file():
            missing.append(record["file_name"])
            continue
        if path.stat().st_size != record["bytes"]:
            mismatched.append({"file": record["file_name"], "reason": "size"})
            continue
        if sha256_file(path) == record["sha256"]:
            verified += 1
        else:
            mismatched.append({"file": record["file_name"], "reason": "sha256"})

    # image-level labels: flat {file_name: 0|1}
    label_by_name = {name: int(label) for name, label in image_labels.items()}
    label_rows = list(label_by_name.items())
    label_counts = Counter(label_by_name.values())

    # COCO boxes
    coco_images = {item["file_name"] if "file_name" in item else item.get("image_id"): item
                   for item in coco.get("images", [])}
    boxes_per_image = Counter()
    for annotation in coco.get("annotations", []):
        boxes_per_image[annotation["image_id"]] += 1
    coco_id_to_name = {item["id"]: item["file_name"] for item in coco.get("images", [])
                       if "file_name" in item}

    # folds
    fold_rows = list(csv.DictReader((DATA / "official1100_grouped_folds.csv").open(encoding="utf-8")))
    fold_column = next((name for name in fold_rows[0] if "fold" in name.lower()), None)
    group_column = next((name for name in fold_rows[0]
                         if "group" in name.lower() or "source" in name.lower()), None)
    name_column = next((name for name in fold_rows[0]
                        if name.lower() in {"file_name", "image", "filename", "file"}), None)
    fold_sizes = Counter(row[fold_column] for row in fold_rows)
    fold_fire = defaultdict(Counter)
    for row in fold_rows:
        fold_fire[row[fold_column]][label_by_name.get(row[name_column])] += 1
    groups = Counter(row[group_column] for row in fold_rows) if group_column else {}

    payload = {
        "script": "a07_verify_official1100_20261123.py",
        "data_root": str(DATA),
        "images": {
            "declared": len(records),
            "present_on_disk": len(list((DATA / "images").iterdir())),
            "sha256_verified": verified,
            "mismatched": mismatched[:20],
            "missing": missing[:20],
        },
        "labels": {
            "rows": len(label_rows),
            "label_counts": {str(k): v for k, v in label_counts.items()},
            "format": "flat {file_name: 0|1}",
        },
        "coco": {
            "images": len(coco.get("images", [])),
            "annotations": len(coco.get("annotations", [])),
            "categories": len(coco.get("categories", [])),
            "images_with_boxes": sum(1 for value in boxes_per_image.values() if value > 0),
            "boxes_total": sum(boxes_per_image.values()),
        },
        "folds": {
            "rows": len(fold_rows),
            "columns": list(fold_rows[0].keys()),
            "fold_column": fold_column,
            "group_column": group_column,
            "name_column": name_column,
            "fold_sizes": dict(sorted(fold_sizes.items())),
            "fold_label_counts": {fold: {str(k): v for k, v in counter.items()}
                                  for fold, counter in sorted(fold_fire.items())},
            "group_count": len(groups),
            "groups": dict(groups.most_common(20)),
        },
        "notes": [
            "earlier screening: 47 near-grayscale frames, 42 of them in one fold",
            "418 small-fire training images, 363 with warm pixels inside the fire box",
            "196/236 fire-free images also show warm pixels -> warm colour is a candidate "
            "locator, not a decision rule",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "A_官方1100输入核验_20261123.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"images_verified": f"{verified}/{len(records)}",
                      "mismatched": len(mismatched), "missing": len(missing),
                      "label_counts": payload["labels"]["label_counts"],
                      "fold_sizes": payload["folds"]["fold_sizes"],
                      "columns": payload["folds"]["columns"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
