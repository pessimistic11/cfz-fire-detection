"""A03a: deterministically pick a 24-image consistency subset and stage two copies.

Copy 1 keeps the manifest-relative layout for the official entry point.
Copy 2 renames and reorders the same pixels to prove the score of one image does
not depend on its path name, its directory, or its neighbours.
"""
import hashlib
import json
import shutil
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/打榜研究合并标签_1200张_20261123.json")
STUDY_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
STAGE = A_ROOT / "out" / "一致性检查"


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest["images"]

    strata = {}
    for item in records:
        key = (item["split"], item["label_source"], str(item["fire_label"]))
        strata.setdefault(key, []).append(item)

    picked = []
    # deterministic order inside each stratum: by sha256, take spread positions
    for key in sorted(strata, key=lambda k: (k[0], k[1], k[2])):
        bucket = sorted(strata[key], key=lambda x: x["sha256"])
        for fraction in (0.05, 0.35, 0.65):
            if bucket:
                picked.append(bucket[int(fraction * (len(bucket) - 1))])

    # one human small-fire positive from each split, plus one large image and one small
    for split in ("调参", "留出"):
        small = [x for x in records if x["split"] == split and x["small_fire_label"] == 1]
        if small:
            picked.append(sorted(small, key=lambda x: x["sha256"])[0])
    by_area = []
    for item in records:
        path = STUDY_ROOT / item["path"]
        by_area.append((path.stat().st_size, item))
    by_area.sort(key=lambda pair: pair[0])
    picked.append(by_area[-1][1])
    picked.append(by_area[len(by_area) // 2][1])

    unique = []
    seen = set()
    for item in picked:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        unique.append(item)
    if len(unique) > 24:
        unique = unique[:24]

    if STAGE.exists():
        shutil.rmtree(STAGE)
    official = STAGE / "官方入口"
    renamed = STAGE / "改名重排"
    official.mkdir(parents=True)
    renamed.mkdir(parents=True)

    staging = []
    for index, item in enumerate(unique, start=1):
        source = STUDY_ROOT / item["path"]
        target = official / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        new_name = f"z{index:03d}_{hashlib.sha256(item['id'].encode()).hexdigest()[:8]}{source.suffix}"
        new_target = renamed / f"sub{index % 3}" / new_name
        new_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, new_target)
        staging.append({"id": item["id"], "split": item["split"],
                        "label_source": item["label_source"],
                        "fire_label": str(item["fire_label"]),
                        "small_fire_label": str(item["small_fire_label"]),
                        "sha256": item["sha256"],
                        "official_rel": item["path"],
                        "renamed_rel": new_target.relative_to(STAGE).as_posix()})

    ids_file = STAGE / "subset_ids.txt"
    ids_file.write_text("\n".join(item["id"] for item in unique) + "\n", encoding="utf-8")
    (STAGE / "subset_manifest.json").write_text(
        json.dumps({"images": staging,
                    "strata_covered": sorted({f"{s[0]}/{s[1]}/{s[2]}" for s in strata})},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"picked {len(unique)} images")
    for row in staging:
        print(row["id"], row["split"], row["label_source"], row["fire_label"],
              row["small_fire_label"], row["sha256"][:12])


if __name__ == "__main__":
    main()
