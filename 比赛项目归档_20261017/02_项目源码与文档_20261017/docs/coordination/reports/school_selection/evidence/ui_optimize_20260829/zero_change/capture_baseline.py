"""Capture prediction baselines for the UI-optimization zero-change check.

Usage:
    .venv-school-demo/Scripts/python.exe .agent_tmp/ui_optimize_20260829/capture_baseline.py <output_dir>

Runs the untouched gradio_app callbacks on three images (positive / clean
negative / hard negative) and two videos (all-clear synthetic / state-machine
synthetic) on CPU, then saves the decision-relevant fields that the
zero-change acceptance compares. Timing fields, temp paths and session UUIDs
are intentionally excluded from the snapshot.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.school_selection import gradio_app  # noqa: E402

HERE = Path(__file__).resolve().parent
POSITIVE_IMAGE = PROJECT_ROOT / "data/npu_smoke/images/20250526_firesmoke_00021.jpg"
NEGATIVE_CLEAR = HERE / "assets/negative_clear_AoF00008.jpg"
NEGATIVE_HARD = PROJECT_ROOT / "data/npu_smoke/images/0ceaac62c19eb77b75d3d34475d3615e_07580.jpg"
VIDEO_ALL_CLEAR = PROJECT_ROOT / "runs/school_selection_20260826/stage6/smoke/synthetic_clear_fire_clear.mp4"
VIDEO_STATE_MACHINE = HERE / "baseline_state_machine_input.mp4"

IMAGE_FIELDS = [
    "final_label",
    "global_seed_scores",
    "global_ensemble_score",
    "threshold_distance",
    "positive_votes",
    "global_boxes",
    "research_route_recommended",
    "uncertainty_reason",
]

TIMELINE_FIELDS = [
    "frame_index",
    "frame_label",
    "state",
    "transition",
    "window_positive_count",
    "consecutive_negatives",
]

# 时效性字段：允许前后不同，不参与逐值比较
SUMMARY_EXCLUDE = {"平均B0推理毫秒每帧"}


def capture_image(path: Path, device: str = "cpu") -> dict:
    _, _, record, _ = gradio_app.infer_for_demo(str(path), device)
    return {field: record.get(field) for field in IMAGE_FIELDS}


def capture_video(path: Path, device: str = "cpu") -> dict:
    _, summary, _, jsonl_path = gradio_app.infer_video_for_demo(str(path), device, 1, 300)
    timeline = []
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        timeline.append({field: event.get(field) for field in TIMELINE_FIELDS})
    clean_summary = {k: v for k, v in summary.items() if k not in SUMMARY_EXCLUDE}
    return {"summary": clean_summary, "timeline": timeline}


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "positive_image": capture_image(POSITIVE_IMAGE),
        "negative_clear_image": capture_image(NEGATIVE_CLEAR),
        "negative_hard_image": capture_image(NEGATIVE_HARD),
        "video_all_clear": capture_video(VIDEO_ALL_CLEAR),
        "video_state_machine": capture_video(VIDEO_STATE_MACHINE),
    }
    out_file = out_dir / "prediction_baseline.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_file}")
    for key in ("positive_image", "negative_clear_image", "negative_hard_image"):
        item = result[key]
        print(f"{key}: label={item['final_label']} ensemble={item['global_ensemble_score']:.6f}")
    for key in ("video_all_clear", "video_state_machine"):
        summary = result[key]["summary"]
        print(f"{key}: final={summary.get('最终状态')} positives={summary.get('B0正帧数')}/{summary.get('处理帧数')}"
              f" transitions={summary.get('状态切换')}")


if __name__ == "__main__":
    main()
