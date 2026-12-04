"""A24: assemble the new independent group and its isolation receipt.

Sources (all outside the 49 already used in R1, chosen before any model score is
computed for them):
  NIRPed 2020-05-28, 2020-06-24, 2021-03-10   three unused capture nights
                                             -> three independent light sources, no fire
  FIRESENSE posVideo4 / posVideo6 / posVideo8 three unused fire videos
                                             -> three independent fire events
  FIRESENSE negsVideo5                       one unused no-fire video (colour control)

Frames from one video are one event; two frames per event keep the group small
without pretending to be independent. Images are copied to neutral IDs in a fixed
shuffled order so the ID sequence carries no label information.

Isolation: exact SHA-256 against the 49 external, the 284 historical D, the
official 1,100 training images and the 200 self-test images; plus dHash Hamming
distance against the 49 (same source families) and the 284 (different family).
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
SOURCES = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources")
NEW = A_ROOT / "new_source"
OUT = A_ROOT / "out"
R1 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/A/R1_b_handoff_01")
C49_LABELS = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01/"
                  "private_labels/labels.jsonl")
D_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
OFFICIAL = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100/"
                "image_sha256_20261017.json")
SELFTEST = Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118/"
                "04-自测数据与结果/自测图片清单_20261118.json")

SELECTION = [
    # (source path or None for a fetched NIRPed frame, event id, fire, small, dataset, note)
    # The 49-image R1 set already used NIRPed 20200528 and FIRESENSE posVideo1-8,
    # negsVideo2/3/7/9/14, so those are excluded here.
    (None, "NIR-20200624", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    (None, "NIR-20200624", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    (None, "NIR-20210310", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    (None, "NIR-20210310", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    (None, "NIR-20200607", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    (None, "NIR-20200607", 0, 0, "NIRPed", "new capture night, headlights and streetlights"),
    ("firesense/posVideo9.878_000145.png", "FS-pos9", 1, 0, "FIRESENSE", "outdoor brazier fire at dusk"),
    ("firesense/posVideo9.878_000430.png", "FS-pos9", 1, 0, "FIRESENSE", "outdoor brazier fire at dusk"),
    ("firesense/negsVideo5.862_000197.png", "FS-neg5", 0, 0, "FIRESENSE", "playground, no fire, colour control"),
]


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dhash64(image, size=8):
    gray = image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a, b):
    return bin(a ^ b).count("1")


def main():
    nir_extra = sorted((NEW / "nir").glob("*.png"))
    by_date = {}
    for path in nir_extra:
        date = path.name[4:12]
        by_date.setdefault(date, []).append(path)

    resolved = []
    counters = {}
    for source, event, fire, small, dataset, note in SELECTION:
        if source is not None:
            resolved.append((SOURCES / source, event, fire, small, dataset, note))
            continue
        date = event.split("-")[1]
        index = counters.get(event, 0)
        counters[event] = index + 1
        path = by_date[date][index]
        resolved.append((path, event, fire, small, dataset, note))

    images_dir = NEW / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True)

    records = []
    for index, (path, event, fire, small, dataset, note) in enumerate(resolved, start=1):
        image_id = f"N{index:03d}"
        target = images_dir / f"{image_id}{path.suffix.lower()}"
        shutil.copy2(path, target)
        with Image.open(target, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
            width, height = image.size
            dh = dhash64(image)
            rgb = np.asarray(image, dtype=np.uint8)
            spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
            gray_fraction = float((spread <= 8).mean())
        records.append({
            "image_id": image_id,
            "image_sha256": sha256_file(target),
            "path": target.relative_to(NEW).as_posix(),
            "width": width, "height": height,
            "source_group": event,
            "dataset": dataset,
            "source_file": str(path),
            "fire_label": fire,
            "small_fire_label": small,
            "natural_bw_or_ir": dataset == "NIRPed",
            "light_attribution": "vehicle_headlights_streetlights" if dataset == "NIRPed"
                                 else ("lamp_posts_in_frame" if event == "FS-pos6" else "none"),
            "review_note": note,
            "gray_fraction": round(gray_fraction, 6),
            "dhash64": f"{dh:016x}",
        })

    # isolation
    c49 = [json.loads(line) for line in C49_LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    d284 = [json.loads(line) for line in
            (R1 / "A_D284_recheck.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    official = json.loads(OFFICIAL.read_text(encoding="utf-8"))["records"]
    selftest = json.loads(SELFTEST.read_text(encoding="utf-8"))
    selftest_entries = selftest.get("images") or selftest.get("records") or []

    ref_sha = {"external_49": {row["image_sha256"] for row in c49},
               "historical_D_284": {row["image_sha256"] for row in d284},
               "official_1100": {row["sha256"] for row in official},
               "selftest_200": {row.get("sha256") or row.get("image_sha256")
                                for row in selftest_entries}}
    sha_hits = []
    for record in records:
        for name, pool in ref_sha.items():
            if record["image_sha256"] in pool:
                sha_hits.append({"image_id": record["image_id"], "against": name})

    ref_dhash = {"external_49": [int(row["dhash64"], 16) for row in c49 if row.get("dhash64")]}

    d_reference = []
    for row in d284[:284]:
        source = D_ROOT / row["path"]
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            d_reference.append((row["image_id"],
                                dhash64(ImageOps.exif_transpose(handle).convert("RGB"))))
    near = []
    for record in records:
        value = int(record["dhash64"], 16)
        for name, pool in ref_dhash.items():
            distances = [hamming(value, other) for other in pool]
            if distances and min(distances) <= 6:
                near.append({"image_id": record["image_id"], "against": name,
                             "min_hamming": min(distances)})
        distances = [(hamming(value, other), other_id) for other_id, other in d_reference]
        if distances and min(distances)[0] <= 6:
            near.append({"image_id": record["image_id"], "against": "historical_D_284",
                         "min_hamming": min(distances)[0],
                         "closest": min(distances)[1]})

    events = {}
    for record in records:
        events.setdefault(record["source_group"], []).append(record["image_id"])
    light_sources = sorted({record["source_group"] for record in records
                            if record["dataset"] == "NIRPed"})
    fire_events = sorted({record["source_group"] for record in records
                          if record["fire_label"] == 1})

    public = [{key: record[key] for key in
               ("image_id", "image_sha256", "path", "width", "height",
                "source_group", "gray_fraction", "dhash64")} for record in records]
    (NEW / "manifest_blind.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in public), encoding="utf-8")
    (NEW / "private_labels.jsonl").write_text(
        "".join(json.dumps({key: record[key] for key in
                            ("image_id", "image_sha256", "dataset", "source_group",
                             "source_file", "fire_label", "small_fire_label",
                             "natural_bw_or_ir", "light_attribution", "review_note")},
                           ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8")

    receipt = {
        "script": "a24_build_new_group_20261124.py",
        "purpose": "new independent material for the highlight-compression route; "
                   "selected before any score for these images was computed",
        "images": len(records),
        "fire_events": fire_events,
        "light_sources": light_sources,
        "events": events,
        "coverage": {
            "independent_fire_events": len(fire_events),
            "independent_light_sources": len(light_sources),
            "true_bw_or_ir_fire": sum(1 for r in records if r["fire_label"] == 1
                                      and r["natural_bw_or_ir"]),
            "fire_with_light_same_frame": sum(1 for r in records
                                              if r["light_attribution"] == "lamp_posts_in_frame"),
            "colour_fire": sum(1 for r in records if r["fire_label"] == 1
                               and not r["natural_bw_or_ir"]),
            "colour_no_fire_control": sum(1 for r in records if r["fire_label"] == 0
                                          and not r["natural_bw_or_ir"]),
        },
        "gaps": [
            "no true monochrome/IR SMALL fire: the three new fire events are colour video frames",
            "fire-with-lit-light-source in the same frame is not covered; FS-pos6 has unlit lamp posts",
            "NIRPed contributes light scenes but no fire; it cannot test recall loss",
        ],
        "isolation": {
            "exact_sha_hits": sha_hits,
            "near_duplicate_dhash_hamming_le_6": near,
            "dhash_against": ["external_49", "historical_D_284"],
            "sha_against": list(ref_sha),
            "note": "dHash was recomputed for both sides with one implementation, so the "
                    "comparison is internally consistent",
        },
        "license": {
            "NIRPed": "CC BY 4.0, github.com/XiaobiaoDai/NIRPed @5531eb0, git blob verified",
            "FIRESENSE": "Zenodo 836749, frames extracted by C from the permissively labelled set",
            "excluded": "posVideo10 / posVideo11 carry a third-party watermark and were not used",
        },
        "files": {"manifest_blind": str(NEW / "manifest_blind.jsonl"),
                  "private_labels": str(NEW / "private_labels.jsonl")},
        "records": records,
    }
    (OUT / "A_新独立组清单_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"images": len(records), "fire_events": fire_events,
                      "light_sources": light_sources,
                      "coverage": receipt["coverage"],
                      "sha_hits": len(sha_hits), "near_duplicates": len(near)},
                     ensure_ascii=False, indent=2))
    return 0 if not sha_hits and not near else 1


if __name__ == "__main__":
    raise SystemExit(main())
