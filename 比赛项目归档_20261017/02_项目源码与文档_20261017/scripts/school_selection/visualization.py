"""Visual presentation helpers for school-selection inference records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SEED_COLORS = ((46, 204, 113), (52, 152, 219), (241, 196, 15))


def select_display_boxes(
    record: dict,
    *,
    minimum_confidence: float = 0.01,
    max_per_seed: int = 5,
) -> list[tuple[int, dict]]:
    """Select a stable, uncluttered subset while retaining each seed's top box."""
    if max_per_seed < 1:
        raise ValueError("max_per_seed must be positive")
    selected: list[tuple[int, dict]] = []
    for seed_index, boxes in enumerate(record.get("global_boxes", [])):
        ordered = sorted(boxes, key=lambda box: float(box["confidence"]), reverse=True)
        visible = [box for box in ordered if float(box["confidence"]) >= minimum_confidence]
        if not visible and ordered:
            visible = ordered[:1]
        selected.extend((seed_index, box) for box in visible[:max_per_seed])
    return selected


def render_record(
    image: Image.Image | Path | str,
    record: dict,
    *,
    minimum_confidence: float = 0.01,
    max_per_seed: int = 5,
) -> Image.Image:
    """Draw seed-colored boxes and the authoritative B0 decision."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            canvas = opened.convert("RGB")
    else:
        canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    line_width = max(2, round(min(canvas.size) / 320))
    seed_ids = record.get("global_seed_ids", [0, 1, 2])

    for seed_index, box in select_display_boxes(
        record,
        minimum_confidence=minimum_confidence,
        max_per_seed=max_per_seed,
    ):
        color = SEED_COLORS[seed_index % len(SEED_COLORS)]
        x1, y1, x2, y2 = (float(value) for value in box["xyxy"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f"S{str(seed_ids[seed_index])[-2:]} {float(box['confidence']):.3f}"
        label_box = draw.textbbox((x1, y1), label, font=font)
        label_height = label_box[3] - label_box[1] + 4
        label_width = label_box[2] - label_box[0] + 6
        top = max(0.0, y1 - label_height)
        draw.rectangle((x1, top, x1 + label_width, top + label_height), fill=color)
        draw.text((x1 + 3, top + 2), label, fill=(0, 0, 0), font=font)

    prediction = int(record["final_label"])
    status = "FIRE" if prediction else "NO FIRE"
    status_color = (192, 57, 43) if prediction else (39, 174, 96)
    ensemble = float(record["global_ensemble_score"])
    votes = int(record["positive_votes"])
    route = "REVIEW" if record.get("research_route_recommended") else "DIRECT"
    banner = f"{status} | ensemble={ensemble:.4f} | votes={votes}/3 | {route} | authority=B0"
    banner_box = draw.textbbox((0, 0), banner, font=font)
    banner_height = banner_box[3] - banner_box[1] + 12
    draw.rectangle((0, 0, canvas.width, banner_height), fill=status_color)
    draw.text((6, 6), banner, fill=(255, 255, 255), font=font)
    return canvas


def presentation_summary(record: dict) -> dict:
    """Return the compact fields shown in the Gradio decision panel."""
    reasons = list(record.get("uncertainty_reason") or [])
    latency = record.get("latency_ms") or {}
    return {
        "主判定": "有火" if int(record["final_label"]) else "无火",
        "决策权威": record.get("decision_authority", "B0_N3_three_seed"),
        "三seed分数": [round(float(score), 6) for score in record["global_seed_scores"]],
        "集成分数": round(float(record["global_ensemble_score"]), 6),
        "冻结阈值": round(
            float(record["global_ensemble_score"]) - float(record["threshold_distance"])
            if int(record["final_label"])
            else float(record["global_ensemble_score"]) + float(record["threshold_distance"]),
            6,
        ),
        "正例投票": f"{int(record['positive_votes'])}/3",
        "研究复核建议": bool(record.get("research_route_recommended")),
        "路由原因": reasons or ["none"],
        "总推理耗时ms": round(float(latency.get("total_batch_share", 0.0)), 3),
        "B5决策权限": "五折未过门槛，已拒绝；最终保持B0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--record-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-confidence", type=float, default=0.01)
    parser.add_argument("--max-per-seed", type=int, default=5)
    args = parser.parse_args()
    first_record = next(
        (line for line in args.record_jsonl.read_text(encoding="utf-8-sig").splitlines() if line.strip()),
        None,
    )
    if first_record is None:
        raise ValueError("record JSONL is empty")
    record = json.loads(first_record)
    rendered = render_record(
        args.image,
        record,
        minimum_confidence=args.minimum_confidence,
        max_per_seed=args.max_per_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(args.output)
    print(json.dumps({"ok": True, "output": str(args.output), "file_name": record["file_name"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
