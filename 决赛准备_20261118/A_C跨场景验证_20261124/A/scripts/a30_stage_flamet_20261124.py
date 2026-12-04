"""A30: pick visibly burning FLAME-T frames and stage the new cross-scene batch.

The 49-image set used one Tau frame per camera at five points, all from the same
prescribed burn. This round adds NEW camera components from the same event
(A35 and Lepton sensors at six points, plus the unused Tau at Point E) because
they are real grey thermal fire and therefore actually enter A's re-judging range.

Frames are chosen by a brightness proxy computed on the decoded pixels (count of
near-white pixels = flame area), so the fire is visible rather than an ember dot.
Selection uses no model score and no label.

Outputs into 数据/: images/, manifest_blind_20261124.jsonl, private_labels_20261124.jsonl,
selection_receipt_20261124.json
"""
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
DATA = ROOT / "数据"
ZIP = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources/FLAME-T.zip")
USED = {"FLAME-T/Point F/images/Tau_741.jpeg", "FLAME-T/Point A/images/Tau_62.jpeg",
        "FLAME-T/Point D/images/Tau_485.jpeg", "FLAME-T/Point B/images/Tau_243.jpeg",
        "FLAME-T/Point C/images/Tau_292.jpeg"}
SENSORS = ("A35", "Lepton", "Tau")   # Tau only at the unused Point E is eligible


def flame_proxy(data):
    from io import BytesIO
    with Image.open(BytesIO(data)) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return int((gray >= 235).sum()), int(gray.max()), gray.shape


def main():
    zip_handle = zipfile.ZipFile(ZIP)
    names = [n for n in zip_handle.namelist()
             if n.lower().endswith((".jpg", ".jpeg", ".png")) and n not in USED]
    by_component = defaultdict(list)
    for name in names:
        parts = name.split("/")
        point, filename = parts[1], parts[-1]
        sensor = filename.split("_")[0]
        by_component[(point, sensor)].append(name)

    picks = []
    for (point, sensor), members in sorted(by_component.items()):
        if sensor == "Tau" and point != "Point E":
            continue  # Tau already represented at the five original points
        scored = []
        for name in members:
            data = zip_handle.read(name)
            area, peak, shape = flame_proxy(data)
            scored.append((area, peak, name, shape))
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
        picks.extend(scored[:2])

    images_dir = DATA / "images"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True)
    records = []
    for index, (area, peak, name, shape) in enumerate(picks, start=1):
        image_id = f"T{index:03d}"
        data = zip_handle.read(name)
        suffix = Path(name).suffix.lower()
        target = images_dir / f"{image_id}{suffix}"
        target.write_bytes(data)
        point = name.split("/")[1]
        sensor = Path(name).name.split("_")[0]
        records.append({
            "image_id": image_id,
            "image_sha256": hashlib.sha256(data).hexdigest(),
            "path": target.relative_to(DATA).as_posix(),
            "source_group": f"FLAME-T-{point.replace(' ', '')}-{sensor}",
            "source_member": name,
            "dataset": "FLAME-T",
            "event_id": "FLAME-T-prescribed-burn",
            "camera": f"{point}/{sensor}",
            "imaging": "real_grey_thermal",
            "fire_label": 1,
            "small_fire_label": 1,
            "light_attribution": "none",
            "fire_with_lit_light": False,
            "flame_area_px": area,
            "peak": peak,
            "width": shape[1],
            "height": shape[0],
            "license": "CC BY-NC 4.0, Mendeley x6gty88k4f v2, internal non-commercial research",
        })
    public = [{key: record[key] for key in
               ("image_id", "image_sha256", "path", "source_group", "event_id",
                "dataset", "camera", "imaging", "width", "height")} for record in records]
    (DATA / "manifest_blind_20261124.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in public), encoding="utf-8")
    (DATA / "private_labels_20261124.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8")
    receipt = {
        "script": "a30_stage_flamet_20261124.py",
        "zip": str(ZIP), "zip_sha256": hashlib.sha256(ZIP.read_bytes()).hexdigest(),
        "excluded_used_members": sorted(USED),
        "selection_rule": "per (point, sensor) component, keep the two frames with the largest "
                          "near-white pixel count (flame area), tie-break on peak value then name; "
                          "no model score and no label used",
        "images": len(records),
        "components": len({record["source_group"] for record in records}),
        "event": "single prescribed burn (FLAME-T); cameras A35/Lepton at six points plus Tau at E",
        "records": records,
    }
    (DATA / "selection_receipt_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['image_id']} {record['source_group']:22s} area={record['flame_area_px']:>6} "
              f"peak={record['peak']:>3} {record['width']}x{record['height']}")
    print(json.dumps({"images": len(records),
                      "components": receipt["components"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
