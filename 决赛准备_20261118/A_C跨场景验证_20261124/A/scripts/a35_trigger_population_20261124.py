"""A35: how large is the population A can act on, across the whole 1,200 study set.

The rule needs p >= 0.90 AND >= 98% low-chroma pixels. This measures how many of
the 1,200 frozen study images satisfy that conjunction and what they are, using
the already-cached scores (no new forward) and a chroma scan only for the
p >= 0.90 subset. It is a mechanism measurement, not a candidate evaluation.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

STUDY = Path("F:/AI/离线火情规则研究_1200张_20261123")
MANIFEST = STUDY / "打榜策略对照_20261123" / "打榜研究合并标签_1200张_20261123.json"
CACHE = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数/out/"
             "A_21视图分数_20261124.jsonl")
OUT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124/A/out")


def main():
    manifest = {item["id"]: item for item in
                json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]}
    scores = {json.loads(line)["id"]: json.loads(line) for line in
              CACHE.read_text(encoding="utf-8").splitlines() if line.strip()}

    counts = Counter()
    triggers = {"调参": [], "留出": []}
    high_score = {"调参": 0, "留出": 0}
    for image_id, item in manifest.items():
        p = scores[image_id]["score"]
        if p < 0.90:
            continue
        high_score[item["split"]] += 1
        source = STUDY / item["path"]
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            rgb = np.asarray(ImageOps.exif_transpose(handle).convert("RGB"), dtype=np.uint8)
        spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        low = float((spread <= 8).mean())
        counts[(item["split"], low >= 0.98)] += 1
        if low >= 0.98:
            triggers[item["split"]].append({
                "image_id": image_id, "split": item["split"], "p": p,
                "low_chroma_fraction": round(low, 4),
                "fire_label": item["fire_label"],
                "label_source": item["label_source"],
                "small_fire_label": item["small_fire_label"],
            })

    payload = {
        "script": "a35_trigger_population_20261124.py",
        "study_images": len(manifest),
        "high_score_images": high_score,
        "high_score_total": sum(high_score.values()),
        "trigger_by_split": {split: len(rows) for split, rows in triggers.items()},
        "trigger_total": sum(len(rows) for rows in triggers.values()),
        "composition": {},
        "split_lowchroma_counts": {
            f"{split}|low_chroma>=0.98={flag}": value
            for (split, flag), value in sorted(counts.items())},
        "detail": triggers,
    }
    for split, rows in triggers.items():
        payload["composition"][split] = dict(Counter(
            f"fire={row['fire_label']}|{row['label_source']}" for row in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "A_触发人群_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("study_images", "high_score_images", "high_score_total",
                       "trigger_by_split", "trigger_total", "composition",
                       "split_lowchroma_counts")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
