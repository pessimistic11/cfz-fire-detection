"""A10: pick the 12 D-group images that A must check before the full view extraction.

Coverage is fixed by the task book: near-grayscale, colourful, small-fire and
critical-score images. The chromaticity statistic below is a SELECTION PROXY on a
128-px thumbnail (mean of max(R,G,B)-min(R,G,B) over channels, normalized). It is
deliberately not B's frozen 10%-grid feature, and it is never used in any rule; it
only decides which 12 images get looked at first.

Output: out/A_12张覆盖样本_20261124.json
"""
import json
import math
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
OLD_SCORES = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out/"
                  "A_H0基础分数_1200张_20261123.json")
STUDY_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
T0 = 0.014730332884937525
LOGIT_T0 = math.log(T0 / (1 - T0))


def chromaticity(path):
    from PIL import Image, ImageOps

    with Image.open(path, formats=["JPEG", "PNG"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((128, 128), Image.Resampling.BILINEAR)
    pixels = image.load()
    width, height = image.size
    total = 0.0
    count = 0
    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            total += max(r, g, b) - min(r, g, b)
            count += 1
    return total / count if count else 0.0


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    old = {item["id"]: item for item in
           json.loads(OLD_SCORES.read_text(encoding="utf-8"))["per_image"]}
    d_items = [item for item in manifest["images"] if item["split"] == "调参"]

    chroma = {}
    for index, item in enumerate(d_items, start=1):
        chroma[item["id"]] = chromaticity(STUDY_ROOT / item["path"])
        if index % 200 == 0:
            print(f"chromaticity {index}/{len(d_items)}", flush=True)

    picked = []
    reasons = {}

    def take(item, reason):
        if item["id"] in reasons:
            reasons[item["id"]] += " + " + reason
            return False
        reasons[item["id"]] = reason
        picked.append(item)
        return True

    by_chroma = sorted(d_items, key=lambda item: (chroma[item["id"]], item["sha256"]))
    humans = [item for item in by_chroma if item["label_source"] == "human"]
    # Quota: 2 grayscale, 3 colourful, 2 small-fire, 3 critical negatives,
    # 1 critical fire positive, 1 high-score pass-through = 12.
    for item in humans[:2]:
        take(item, "near-grayscale")
    for item in list(reversed(humans)):
        if sum(1 for r in reasons.values() if "colourful" in r) >= 3:
            break
        if item["id"] not in reasons:
            take(item, "colourful")

    small = [item for item in d_items if item["small_fire_label"] == 1]
    small.sort(key=lambda item: item["sha256"])
    for fraction in (0.0, 0.5):
        take(small[int(fraction * (len(small) - 1))], "human-small-fire")

    critical = sorted(d_items, key=lambda item: (abs(old[item["id"]]["max_logit"] - LOGIT_T0),
                                                item["sha256"]))
    for item in critical:
        if sum(1 for r in reasons.values() if "critical-near-t0" == r) >= 3:
            break
        if item["id"] not in reasons:
            take(item, "critical-near-t0")

    # The risk direction of a 1->0 rule is a true fire hugging the threshold.
    fire_items = [item for item in d_items if item["fire_label"] == 1]
    fire_items.sort(key=lambda item: (abs(old[item["id"]]["max_logit"] - LOGIT_T0),
                                      item["sha256"]))
    take(fire_items[0], "closest-fire-positive-to-t0")

    by_score = sorted(d_items, key=lambda item: -old[item["id"]]["score"])
    for item in by_score:
        if old[item["id"]]["score"] >= 0.99:
            take(item, "high-score-pass-through-candidate")
            break

    # fill to exactly 12 with the closest-score images not yet taken
    for item in critical:
        if len(picked) >= 12:
            break
        take(item, "critical-near-t0-extra")
    for item in by_chroma:
        if len(picked) >= 12:
            break
        take(item, "coverage-fill")

    records = []
    for item in picked[:12]:
        score = old[item["id"]]
        records.append({
            "id": item["id"],
            "path": item["path"],
            "sha256": item["sha256"],
            "label_source": item["label_source"],
            "fire_label": item["fire_label"],
            "small_fire_label": item["small_fire_label"],
            "chroma_proxy_128px": round(chroma[item["id"]], 4),
            "old_max_logit": score["max_logit"],
            "old_score": score["score"],
            "old_prediction": score["prediction_at_t0"],
            "distance_to_logit_t0": round(float(score["max_logit"]) - LOGIT_T0, 6),
            "why": reasons[item["id"]],
        })

    payload = {
        "script": "a10_select_12_samples_20261124.py",
        "purpose": "12-image pre-check coverage before the 1,200-view extraction",
        "chroma_proxy_definition": "mean over a 128-px thumbnail of max(R,G,B)-min(R,G,B), "
                                   "0-255 scale; selection only, not B's frozen feature, "
                                   "never used in any rule",
        "logit_t0": LOGIT_T0,
        "threshold": T0,
        "records": records,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "A_12张覆盖样本_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['id']:6s} {record['why']:36s} chroma={record['chroma_proxy_128px']:7.2f} "
              f"logit={record['old_max_logit']:9.4f} d={record['distance_to_logit_t0']:8.3f} "
              f"p={record['old_score']:.4f} y={record['fire_label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
