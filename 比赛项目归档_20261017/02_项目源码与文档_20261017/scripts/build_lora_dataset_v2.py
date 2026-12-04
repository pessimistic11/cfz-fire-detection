"""Build LoRA v2 training JSONL: fire_yolo train + hardneg v1 + hardneg v2.

`fire_yolo_train`     — primary labeled source (fire/no-fire from official train)
`hardneg_filtered_v1` — curated hard negatives (sunset / orange light) from D-Fire
`hardneg_v2`          — additional hard negatives from another mining pass

Conflict resolution (when a hardneg image appears in fire_yolo_train):
  - hardneg wins (label = 0, no-fire)
  - reason: D-Fire hard negatives are explicit "looks like fire but isn't" cases
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path


def resolve_label(src: str) -> int:
    """Return the label for a given `source` field.

    fire_yolo_train  → 1 (fire) by default (it has both labels, picked by manifest)
    hardneg_v1/v2    → 0 (non-fire; these are explicit hard negatives)
    unknown          → 1 (fire; default to positive in the fire-detection task)
    """
    if src in ("hardneg_v1", "hardneg_v2",
               "fire_yolo_hardneg_filtered_v1_20260708"):
        return 0
    if src == "fire_yolo_train":
        return 1
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fire-yolo-manifest", required=True, type=Path,
                   help="JSONL of fire_yolo train (file_name, label, source)")
    p.add_argument("--hardneg-v1-manifest", type=Path, default=None,
                   help="JSONL of hardneg v1 (file_name, label=0, source)")
    p.add_argument("--hardneg-v2-manifest", type=Path, default=None,
                   help="JSONL of hardneg v2 (file_name, label=0, source)")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--summary-out", type=Path, default=None)
    args = p.parse_args()

    by_source = defaultdict(list)
    for path in [args.fire_yolo_manifest, args.hardneg_v1_manifest, args.hardneg_v2_manifest]:
        if path is None or not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                src = r.get("source", "unknown")
                by_source[src].append(r)

    # Hardneg wins on conflict (drop fire_yolo entries whose file_name
    # appears in any hardneg set).
    hardneg_files = set()
    for src in ("hardneg_v1", "hardneg_v2",
                "fire_yolo_hardneg_filtered_v1_20260708"):
        for r in by_source.get(src, []):
            hardneg_files.add(r["file_name"])

    records = []
    fire_yolo = by_source.get("fire_yolo_train", [])
    n_kept_fire = 0
    n_dropped_fire = 0
    for r in fire_yolo:
        if r["file_name"] in hardneg_files:
            n_dropped_fire += 1
            continue
        records.append({
            "file_name": r["file_name"],
            "label": int(r.get("label", 1)),
            "source": "fire_yolo_train",
        })
        n_kept_fire += 1

    n_hardneg_v1 = 0
    for r in by_source.get("hardneg_v1", []):
        records.append({"file_name": r["file_name"], "label": 0,
                        "source": "hardneg_v1"})
        n_hardneg_v1 += 1
    n_hardneg_v2 = 0
    for r in by_source.get("hardneg_v2", []):
        records.append({"file_name": r["file_name"], "label": 0,
                        "source": "hardneg_v2"})
        n_hardneg_v2 += 1
    n_hardneg_filtered = 0
    for r in by_source.get("fire_yolo_hardneg_filtered_v1_20260708", []):
        records.append({"file_name": r["file_name"], "label": 0,
                        "source": "fire_yolo_hardneg_filtered_v1_20260708"})
        n_hardneg_filtered += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n_total": len(records),
        "n_fire_yolo_kept": n_kept_fire,
        "n_fire_yolo_dropped_as_hardneg": n_dropped_fire,
        "n_hardneg_v1": n_hardneg_v1,
        "n_hardneg_v2": n_hardneg_v2,
        "n_hardneg_filtered_v1": n_hardneg_filtered,
    }
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()