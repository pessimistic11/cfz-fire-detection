"""A31: fetch three more unused NIRPed nights as independent light sources.

NIRPed nights already consumed by the 49-image set: 20180702, 20180710, 20190325,
20190326, 20190503, 20190508, 20200521, 20200525, 20200528, 20200529 (checked from
the private labels). The last round also used 20200607, 20200624, 20210310. This
round takes 20210120, 20210315 and 20200630, each verified against the repository's
git blob SHA.
"""
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
DATA = ROOT / "数据"
SOURCES = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources")
TREE = SOURCES / "nir_tree.json"
COMMIT = "5531eb05a204537236483aae3c91772208f4b4d1"
RAW = f"https://raw.githubusercontent.com/XiaobiaoDai/NIRPed/{COMMIT}/"
DATES = ("20210120", "20210315", "20200630")
PER_DATE = 2


def blob_sha(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def main():
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    entries = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("path", "").lower().endswith(".png"):
                entries.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(tree)
    images_dir = DATA / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    existing = json.loads((DATA / "private_labels_20261124.jsonl").read_text(encoding="utf-8")
                          .splitlines()[0]) if (DATA / "private_labels_20261124.jsonl").exists() else None
    next_index = 1
    if existing:
        lines = (DATA / "private_labels_20261124.jsonl").read_text(encoding="utf-8").splitlines()
        next_index = len([line for line in lines if line.strip()]) + 1

    records = []
    for date in DATES:
        picked = [item for item in entries if date in item["path"]][:PER_DATE]
        if len(picked) < PER_DATE:
            raise SystemExit(f"not enough entries for {date}")
        for item in picked:
            name = item["path"].split("/")[-1]
            with urllib.request.urlopen(RAW + urllib.parse.quote(item["path"]), timeout=60) as response:
                content = response.read()
            if blob_sha(content) != item["sha"] or len(content) != item["size"]:
                raise SystemExit(f"blob verification failed for {name}")
            image_id = f"T{next_index + len(records):03d}"
            target = images_dir / f"{image_id}.png"
            target.write_bytes(content)
            from PIL import Image
            import io
            with Image.open(io.BytesIO(content)) as image:
                width, height = image.size
            records.append({
                "image_id": image_id,
                "image_sha256": hashlib.sha256(content).hexdigest(),
                "path": target.relative_to(DATA).as_posix(),
                "source_group": f"NIRPed-{date}",
                "source_member": item["path"],
                "dataset": "NIRPed",
                "event_id": f"NIRPed-night-{date}",
                "camera": "moving vehicle NIR camera",
                "imaging": "real_near_infrared",
                "fire_label": 0,
                "small_fire_label": 0,
                "light_attribution": "vehicle_headlights_and_streetlights",
                "fire_with_lit_light": False,
                "git_blob": item["sha"],
                "width": width, "height": height,
                "license": "CC BY 4.0, github.com/XiaobiaoDai/NIRPed @5531eb0, git blob verified",
            })
            print(f"  {image_id} {date} {name} {width}x{height} ok", flush=True)

    with (DATA / "private_labels_20261124.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    public = [{key: record[key] for key in
               ("image_id", "image_sha256", "path", "source_group", "event_id",
                "dataset", "camera", "imaging", "width", "height")} for record in records]
    with (DATA / "manifest_blind_20261124.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        for row in public:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"added": len(records), "dates": list(DATES)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
