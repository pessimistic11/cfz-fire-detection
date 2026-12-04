"""A36: freeze the 10-image batch for the trigger-table check.

Members and provenance, decided before any score is computed for this batch:
  * new light source: NIRPed 2020-04-01, two clean raw frames (the only unused
    NIRPed night whose files are not annotated overlays; 2019-01-13 was rejected
    because both files carry burned-in pedestrian boxes and scores)
  * reference light sources: one unused frame each from NIRPed 2020-06-24 and
    2021-03-10, both already used in the previous round's 9-image group, kept only
    as strong-headlight reference members and tagged as such
  * C-confirmed grey small fires: the five FLAME-T Tau frames from the 49-image set
  * C-confirmed fire with a bright window: C0015

Every member is copied under a neutral ID in a fixed order. The label file, the
manifest and a dedup record are written and hashed here, before the model runs.

Writes into 数据/小批12_20261124/: images/, manifest_blind.jsonl, private_labels.jsonl,
dedup_20261124.json, selection_receipt_20261124.json
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
BATCH = ROOT / "数据" / "小批12_20261124"
C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")
PREV_NIR = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩/new_source/nir")
SOURCES = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources")

NEW_LIGHT = ["Data20200401185046_227638F12.png", "Data20200401185112_489299F12.png"]
NEW_LIGHT_DIR = BATCH / "probe"
REF_LIGHT = [
    ("Data20200624203209_355521N850F12.png", "NIRPed-20200624", "headlights and streetlights"),
    ("Data20210310200918_044011N850F12.png", "NIRPed-20210310", "headlights and streetlights"),
]
GREY_FIRE = [("C0016", "Point F/Tau"), ("C0017", "Point A/Tau"), ("C0019", "Point D/Tau"),
             ("C0021", "Point B/Tau"), ("C0034", "Point C/Tau")]
FIRE_LIGHT = ["C0015"]


def resolve_c(cid):
    matches = sorted((C49 / "images").glob(f"{cid}.*"))
    if not matches:
        raise SystemExit(f"missing C image {cid}")
    return matches[0]


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build_member(index, role, source_path, source_group, imaging, fire, small,
                 fire_with_light, note, license_text):
    image_id = f"M{index:02d}"
    suffix = Path(source_path).suffix.lower()
    target = BATCH / "images" / f"{image_id}{suffix}"
    shutil.copy2(source_path, target)
    with Image.open(target, formats=["JPEG", "PNG"]) as handle:
        image = ImageOps.exif_transpose(handle).convert("RGB")
        width, height = image.size
        rgb = np.asarray(image, dtype=np.uint8)
        spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        low_chroma = float((spread <= 8).mean())
        mean = rgb.reshape(-1, 3).mean(axis=0)
        brightness = float(rgb.mean())
        very_bright = float((rgb.max(axis=2) >= 245).mean())
    return {
        "image_id": image_id,
        "image_sha256": sha256_file(target),
        "path": target.relative_to(BATCH).as_posix(),
        "member_role": role,
        "source_group": source_group,
        "imaging": imaging,
        "fire_label": fire,
        "small_fire_label": small,
        "fire_with_lit_light": fire_with_light,
        "width": width, "height": height,
        "low_chroma_fraction": round(low_chroma, 6),
        "mean_brightness": round(brightness, 2),
        "very_bright_fraction": round(very_bright, 6),
        "mean_rgb": [round(float(v), 2) for v in mean],
        "source_file": str(source_path),
        "source_sha256": sha256_file(source_path),
        "review_note": note,
        "license": license_text,
    }


def main():
    images_dir = BATCH / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    (BATCH / "images").mkdir(parents=True)
    records = []
    index = 1
    for name in NEW_LIGHT:
        records.append(build_member(
            index, "new_light_source", NEW_LIGHT_DIR / name, "NIRPed-20200401",
            "real_near_infrared", 0, 0, False,
            "clean raw night frame, pedestrians, no fire, no strong glare in frame",
            "CC BY 4.0, github.com/XiaobiaoDai/NIRPed @5531eb0, git blob verified"))
        index += 1
    for name, group, note in REF_LIGHT:
        records.append(build_member(
            index, "reference_reused_light_source", PREV_NIR / name, group,
            "real_near_infrared", 0, 0, False,
            f"{note}; same capture night already used in the previous round, used here "
            f"only as a strong-headlight reference member",
            "CC BY 4.0, github.com/XiaobiaoDai/NIRPed @5531eb0, git blob verified"))
        index += 1
    for cid, camera in GREY_FIRE:
        records.append(build_member(
            index, "c_confirmed_reference", resolve_c(cid),
            "FLAME-T-prescribed-burn", "real_grey_thermal", 1, 1, False,
            f"C-confirmed grey small fire ({cid}); camera {camera}; FLAME-T prescribed burn",
            "CC BY-NC 4.0, Mendeley x6gty88k4f v2, internal non-commercial research"))
        index += 1
    for cid in FIRE_LIGHT:
        records.append(build_member(
            index, "c_confirmed_reference", resolve_c(cid),
            "FIRESENSE-posVideo2", "visible_colour", 1, 0, True,
            f"C-confirmed fire together with a bright window ({cid})",
            "Zenodo 836749, permissively labelled subset, no third-party watermark"))

    BATCH_IMAGES = [(record["image_id"], record) for record in records]
    manifest = [{key: record[key] for key in
                 ("image_id", "image_sha256", "path", "source_group", "imaging",
                  "width", "height", "member_role")} for record in records]
    (BATCH / "manifest_blind.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest),
        encoding="utf-8")
    (BATCH / "private_labels.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8")

    references = {}
    references["previous_batch_35"] = {
        row["image_sha256"] for row in
        (json.loads(line) for line in
         (ROOT / "数据" / "private_labels_20261124.jsonl").read_text(encoding="utf-8").splitlines()
         if line.strip())}
    references["external_49"] = {
        json.loads(line)["image_sha256"] for line in
        (C49 / "private_labels" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()}
    overlaps = []
    for record in records:
        for name, pool in references.items():
            if record["image_sha256"] in pool:
                overlaps.append({"image_id": record["image_id"], "against": name})
    receipt = {
        "script": "a36_freeze_batch_20261124.py",
        "images": len(records),
        "by_role": {role: sum(1 for record in records if record["member_role"] == role)
                    for role in sorted({record["member_role"] for record in records})},
        "light_sources": sorted({record["source_group"] for record in records
                                 if record["fire_label"] == 0}),
        "fire_events": sorted({record["source_group"] for record in records
                               if record["fire_label"] == 1}),
        "grey_thermal_fire": sum(1 for record in records
                                 if record["imaging"] == "real_grey_thermal"),
        "small_fire": sum(1 for record in records if record["small_fire_label"] == 1),
        "fire_with_lit_light": sum(1 for record in records if record["fire_with_lit_light"]),
        "expected_overlaps_by_design": overlaps,
        "overlap_note": "the six C-confirmed members are intentionally reused from the "
                        "49-image set; only the four NIRPed members are new to this round",
        "selection_warnings": [
            "NIRPed 2019-01-13 was rejected: both repository files carry burned-in pedestrian "
            "boxes and scores, so they are visualisations rather than raw sensor frames",
            "only one genuinely unused, clean NIRPed night remains (2020-04-01); a second "
            "strong-glare light source had to be taken from an already-used night and is tagged "
            "reference_reused_light_source",
            "FLAME-T contributes one prescribed burn only; its five members are one fire event",
        ],
        "manifest_sha256": sha256_file(BATCH / "manifest_blind.jsonl"),
        "labels_sha256": sha256_file(BATCH / "private_labels.jsonl"),
        "frozen_at": "2026-11-24",
        "records": records,
    }
    (BATCH / "selection_receipt_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (BATCH / "dedup_20261124.json").write_text(json.dumps(
        {"references": list(references), "overlaps": overlaps,
         "exact_sha_checked_against": "previous 35-image batch and the 49-image external set",
         "note": "overlaps are expected only for the six C-confirmed members"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['image_id']} {record['member_role']:30s} {record['source_group']:20s} "
              f"fire={record['fire_label']} small={record['small_fire_label']} "
              f"low_chroma={record['low_chroma_fraction']:.4f} bright={record['mean_brightness']:.1f}")
    print(json.dumps({"images": receipt["images"], "by_role": receipt["by_role"],
                      "light_sources": receipt["light_sources"],
                      "fire_events": receipt["fire_events"],
                      "overlaps": len(overlaps)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
