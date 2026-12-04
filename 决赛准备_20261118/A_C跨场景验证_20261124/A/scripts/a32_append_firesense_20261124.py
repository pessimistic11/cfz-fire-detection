"""A32: append colour fire / no-fire controls from unused FIRESENSE videos.

posVideo9 is a second independent fire event (colour, outdoor brazier) and
negsVideo5 a colour no-fire control. posVideo10/11 carry a third-party watermark
and stay excluded, as in the previous round.
"""
import hashlib
import shutil
from pathlib import Path

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
DATA = ROOT / "数据"
SOURCES = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources/firesense")

PICKS = [
    ("posVideo9.878_000145.png", "FS-pos9", 1, 0, "outdoor brazier fire at dusk, colour"),
    ("posVideo9.878_000430.png", "FS-pos9", 1, 0, "outdoor brazier fire at dusk, colour"),
    ("negsVideo5.862_000197.png", "FS-neg5", 0, 0, "playground, no fire, colour control"),
]


def main():
    labels_path = DATA / "private_labels_20261124.jsonl"
    count = len([line for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()])
    images_dir = DATA / "images"
    records = []
    for index, (name, event, fire, small, note) in enumerate(PICKS, start=1):
        image_id = f"T{count + index:03d}"
        source = SOURCES / name
        target = images_dir / f"{image_id}.png"
        shutil.copy2(source, target)
        from PIL import Image
        with Image.open(target) as image:
            width, height = image.size
        records.append({
            "image_id": image_id,
            "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "path": target.relative_to(DATA).as_posix(),
            "source_group": event,
            "source_member": name,
            "dataset": "FIRESENSE",
            "event_id": event,
            "camera": "static surveillance",
            "imaging": "visible_colour",
            "fire_label": fire,
            "small_fire_label": small,
            "light_attribution": "none",
            "fire_with_lit_light": False,
            "width": width, "height": height,
            "review_note": note,
            "license": "Zenodo 836749, permissively labelled subset, no third-party watermark",
        })
    with labels_path.open("a", encoding="utf-8", newline="\n") as handle:
        import json
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (DATA / "manifest_blind_20261124.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        import json
        for record in records:
            handle.write(json.dumps({key: record[key] for key in
                                     ("image_id", "image_sha256", "path", "source_group",
                                      "event_id", "dataset", "camera", "imaging",
                                      "width", "height")}, ensure_ascii=False) + "\n")
    print(f"added {len(records)}: " + ", ".join(r['image_id'] for r in records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
